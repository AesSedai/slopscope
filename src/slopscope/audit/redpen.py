"""Local RedPen scores for comparing probe sentences with SAE activations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

THRESHOLD = 0.70


@torch.inference_mode()
def score_sentences(model_dir: Path, texts: list[str]) -> np.ndarray:
    """Return the maximum slop probability over real tokens of each sentence."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    if not all(texts):
        raise ValueError("RedPen requires text for every probe sentence.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, local_files_only=True).eval()
    label = model.config.label2id.get("slop")
    if label is None:
        raise ValueError(f"Expected a RedPen token classifier with a 'slop' label in {model_dir}.")

    # Batch similar lengths to limit padding, then scatter back into probe order.
    order = np.argsort([len(text) for text in texts])
    scores = np.zeros(len(texts), dtype=np.float32)
    # Keep the small BERT batches from fanning out across every CPU core.
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    try:
        with tqdm(total=len(texts), desc="RedPen", unit=" sentences", ncols=76) as progress:
            for start in range(0, len(texts), 64):
                indices = order[start : start + 64]
                batch = [texts[i] for i in indices]
                tokens = tokenizer(
                    batch, padding=True, truncation=True, max_length=128,
                    return_overflowing_tokens=True, return_special_tokens_mask=True, return_tensors="pt",
                )
                # An overlength sentence contributes multiple windows to the same maximum.
                rows = tokens.pop("overflow_to_sample_mapping").numpy()
                ignore = tokens.pop("special_tokens_mask").bool() | ~tokens["attention_mask"].bool()
                probs = model(**tokens).logits.softmax(-1)[..., label]
                maxima = probs.masked_fill(ignore, 0).amax(dim=1)
                np.maximum.at(scores, indices[rows], maxima.numpy())
                progress.update(len(batch))
    finally:
        torch.set_num_threads(threads)
    return scores


def compare(scores: np.ndarray, z: np.ndarray, strong: np.ndarray, mid: np.ndarray) -> dict:
    """Correlate continuous scores across the full probe, including zero activations."""
    r = None
    if np.ptp(z) and np.ptp(scores):
        r = float(np.corrcoef(z, scores)[0, 1])
    return {
        "pearson_r": r,
        "strong_flagged": int(np.count_nonzero(scores[strong] >= THRESHOLD)),
        "mid_flagged": int(np.count_nonzero(scores[mid] >= THRESHOLD)),
    }
