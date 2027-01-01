"""Shared frozen-bank scorer for streaming JSONL and HTTP requests."""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path
from typing import Any

import torch

from slopscope.attribution import SentenceEvidence
from slopscope.capture.corpus import count_chats, read_chats
from slopscope.capture.spans import ResolvedRecord, resolve_record_spans
from slopscope.manifest import atomic_write_json
from slopscope.models import SentenceReader, load_model_and_tokenizer
from slopscope.models.decoder import pool_sentences
from slopscope.progress import chat_progress
from slopscope.sae.encoder import AuditedSAEBank

from .engine import aggregate_layer_excess, empty_score_metrics, hit_metrics


class FrozenBankScorer:
    """Thread-safe HF-hook frozen-bank scorer returning full + optional excluded-latent scores."""

    def __init__(
        self,
        model_id: str | None,
        bank_path: Path,
        *,
        dtype: str = "bfloat16",
        device_map: str | dict[str, Any] = "auto",
        trust_remote_code: bool = False,
        exclude_latents: set[tuple[int, int]] | None = None,
        min_words: int | None = None,
        skip_first_token: bool | None = None,
        z_cap: float = 3.0,
        _model_and_tok: tuple[Any, Any] | None = None,
    ) -> None:
        self.bank = AuditedSAEBank.load(bank_path, map_location="cpu")
        resolved_model = model_id or str(self.bank.meta.get("model_id") or "")
        if not resolved_model and _model_and_tok is None:
            raise ValueError("Model ID must be provided via --model or stored in bank metadata.")
        self.model_id = resolved_model or "injected_model"
        self.min_words = int(min_words if min_words is not None else self.bank.meta.get("min_words", 3))
        self.skip_first_token = bool(
            skip_first_token if skip_first_token is not None else self.bank.meta.get("skip_first_token", True)
        )
        self.z_cap = float(z_cap)
        self.exclude_latents = exclude_latents or set()

        if _model_and_tok is not None:
            self.model, self.tok = _model_and_tok
        else:
            self.model, self.tok = load_model_and_tokenizer(
                self.model_id,
                dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )

        self.reader = SentenceReader(self.model, self.bank.layers)
        self.bank = self.bank.to_layer_devices(self.reader.layers)
        self.layer_path = self.reader.path
        self.hook_layers = self.reader.indices
        self.keep_masks: dict[int, torch.Tensor] = {
            L: torch.tensor(
                [(L, int(lid)) not in self.exclude_latents for lid in self.bank[L].target_ids.tolist()],
                dtype=torch.bool,
            )
            for L in self.hook_layers
        }
        self._lock = threading.Lock()

    def _score_chat(self, resolved: ResolvedRecord):
        sentences = [
            SentenceEvidence(self.tok, resolved.input_ids, ms, es, s["text"])
            for ms, es, s in zip(resolved.meas_spans, resolved.exact_spans, resolved.sentences)
        ]
        highlights = defaultdict(list)

        def project(layer, h):
            entry = self.bank[layer]
            means = pool_sentences(h, resolved.meas_spans)
            _, z = entry.standardized_excess(means.to(entry.tau_act.device, non_blocking=True))
            z = z.cpu()
            strong = defaultdict(list)
            for row, column in (z >= 1).nonzero().tolist():
                strong[row].append(column)
            if strong:
                ids = entry.target_ids.tolist()
                for row, columns in strong.items():
                    sentence = sentences[row]
                    spans = sentence.highlights(entry.encoder, h, [ids[c] for c in columns])
                    for c in columns:
                        if ids[c] in spans:
                            highlights[entry.names[c]].append({
                                "layer": layer, "latent_id": ids[c], "sentence": row,
                                "text": sentence.text, **spans[ids[c]],
                            })
            return z

        scores = self.reader.read_tokens(resolved.input_ids, project)

        def aggregate(filtered=False):
            metrics = aggregate_layer_excess(
                self.bank, scores, n_sents=len(sentences), z_cap=self.z_cap,
                keep_masks=self.keep_masks if filtered else None,
            )
            for hit in metrics["hit_details"]:
                hit["highlights"] = [
                    span for span in highlights[hit["name"]]
                    if not filtered or (span["layer"], span["latent_id"]) not in self.exclude_latents
                ]
            return metrics

        full = aggregate()
        return full, aggregate(filtered=True) if self.exclude_latents else full

    @torch.no_grad()
    def score_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score the same completed chats used by the offline scorer."""
        out: list[dict[str, Any]] = []
        with self._lock:
            for chat in items:
                resolved = resolve_record_spans(
                    chat, self.tok, min_words=self.min_words, skip_first_token=self.skip_first_token
                )
                n_toks = len(resolved.input_ids)
                if not resolved.meas_spans:
                    empty = empty_score_metrics(excluded_short=resolved.excluded_short)
                    out.append(
                        {
                            "n_sents": 0,
                            "n_tokens": n_toks,
                            "excluded_short": resolved.excluded_short,
                            "full": empty,
                            "filtered": empty,
                        }
                    )
                    continue

                full_res, filt_res = self._score_chat(resolved)
                out.append(
                    {
                        "n_sents": len(resolved.meas_spans),
                        "n_tokens": n_toks,
                        "excluded_short": False,
                        "full": full_res,
                        "filtered": filt_res,
                    }
                )
        return out


def score_jsonl_with_bank(
    *,
    model_id: str | None,
    bank_path: Path,
    input_jsonl: Path,
    out_jsonl: Path,
    dtype: str = "bfloat16",
    device_map: str | dict[str, Any] = "auto",
    trust_remote_code: bool = False,
    min_words: int | None = None,
    skip_first_token: bool | None = None,
    z_cap: float = 3.0,
    limit: int | None = None,
    _model_and_tok: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Stream-score every record in `input_jsonl` with an `AuditedSAEBank` line-by-line."""
    t0 = time.monotonic()
    if not input_jsonl.exists():
        raise FileNotFoundError(f"Score input file not found: {input_jsonl}")
    if limit is not None and limit < 0:
        raise ValueError("--limit must be nonnegative.")
    summary_path = out_jsonl.with_suffix(".summary.json")
    for path in (out_jsonl, summary_path):
        if path.exists() and (path.samefile(input_jsonl) or (bank_path.exists() and path.samefile(bank_path))):
            raise ValueError("Score output and summary must be separate from the input and bank files.")

    total = count_chats([input_jsonl])
    if limit is not None and total is not None:
        total = min(total, limit)
    scorer = FrozenBankScorer(
        model_id,
        bank_path,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        min_words=min_words,
        skip_first_token=skip_first_token,
        z_cap=z_cap,
        _model_and_tok=_model_and_tok,
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0
    total_sents = 0
    hits = strong_sentences = 0
    huber = weighted_huber = 0.0

    chats = islice(read_chats([input_jsonl]), limit)
    with out_jsonl.open("w", encoding="utf-8") as fout, chat_progress("Scoring", total, chats) as progress:
        for rec in progress:
            metrics = scorer.score_batch([rec])[0]["full"]
            total_sents += metrics["n_sents"]
            fout.write(json.dumps({**rec, "slopscope": metrics}, ensure_ascii=False) + "\n")
            n_records += 1
            hits += metrics["hits"]
            strong_sentences += metrics["sentences_with_strong_hit"]
            huber += metrics["huber_sum"]
            weighted_huber += metrics["weighted_huber_sum"]

    summary = {
        "n_records": n_records,
        "n_sentences": total_sents,
        **hit_metrics(hits, strong_sentences, total_sents),
        "mean_huber_per_sent": round(huber / total_sents, 4) if total_sents else 0.0,
        "mean_weighted_huber_per_sent": round(weighted_huber / total_sents, 4) if total_sents else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "out_jsonl": str(out_jsonl),
    }
    atomic_write_json(summary_path, summary, indent=2)
    return summary
