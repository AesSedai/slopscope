"""Replay only probe chats containing strong hits. No activation shards are written."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from slopscope.attribution import SentenceEvidence
from slopscope.capture.plan import build_windows, schedule
from slopscope.manifest import sae_ckpt_path
from slopscope.models import SentenceReader, load_model_and_tokenizer
from slopscope.progress import chat_progress
from slopscope.sae.encoder import TopKSAEEncoder
from slopscope.workers import run_gpu_workers


def _project_window(reader, encoders, tok, ids, rows):
    requests = defaultdict(lambda: defaultdict(list))
    sentences = {}
    for i, meta, hits in rows:
        exact = meta["exact_tok_start"], meta["exact_tok_end"]
        measured = meta["tok_start"], meta["tok_end"]
        valid = 0 <= exact[0] <= measured[0] < measured[1] <= exact[1] <= len(ids)
        if not valid or len(ids) != meta["window_tokens"]:
            raise ValueError(
                f"Replay window differs from capture for {meta['job_id']}. Check model and windowing."
            )
        sentences[i] = SentenceEvidence(tok, ids, measured, exact, meta["text"])
        for key in hits:
            layer, lid = map(int, key.split("."))
            requests[layer][i].append(lid)

    def project(layer, h):
        spans = []
        for i, lids in requests[layer].items():
            found = sentences[i].highlights(encoders[layer], h, lids)
            spans.extend((i, f"{layer}.{lid}", span) for lid, span in found.items())
        return spans

    return [span for layer in reader.read_tokens(ids, project).values() for span in layer]


def _worker(report, jobs, mode_dir, model, dtype, trust_remote_code, window_size):
    layers = sorted({int(key.split(".")[0]) for _, rows in jobs for _, _, hits in rows for key in hits})
    model, tok = load_model_and_tokenizer(
        model, dtype=dtype, device_map={"": 0}, trust_remote_code=trust_remote_code
    )
    reader = SentenceReader(model, layers)
    encoders = {
        layer: TopKSAEEncoder.from_checkpoint(sae_ckpt_path(mode_dir, layer)).cuda() for layer in layers
    }
    for messages, rows in jobs:
        windows, _ = build_windows(
            messages, tok, max_tokens=window_size or sys.maxsize, allow_lossy_windowing=bool(window_size)
        )
        pending = defaultdict(list)
        for row in rows:
            pending[row[1]["turn_idx"]].append(row)
        spans = []
        for window in windows:
            batch = [r for t in window.targets for r in pending.pop(window.messages[t]["turn_idx"], [])]
            if batch:
                spans.extend(_project_window(reader, encoders, tok, window.ids.tolist(), batch))
        if pending:
            raise ValueError(f"Missing captured turns in compiled chat {rows[0][1]['job_id']}")
        report(spans)


def add_highlights(
    sentences: dict,
    metas: list[dict],
    mode_dir: Path,
    *,
    jobs_path: Path,
    model: str,
    dtype: str,
    trust_remote_code: bool,
    gpus: list[int],
    window_size: int | None,
    log_dir: Path,
) -> None:
    wanted = defaultdict(list)
    for i, sentence in sentences.items():
        meta = metas[i]
        wanted[meta["job_id"]].append((i, meta, list(sentence["hits"])))
    if not wanted:
        return

    jobs = []
    with jobs_path.open(encoding="utf-8") as f:
        for line in f:
            job = json.loads(line)
            rows = wanted.pop(job["job_id"], None)
            if rows:
                jobs.append((job["messages"], rows))
    if wanted:
        raise ValueError(f"Missing {len(wanted)} captured chats in {jobs_path}")

    # Balance by recorded context length, without loading a tokenizer in the parent.
    def cost(job):
        _, rows = job
        return max(meta["window_tokens"] for _, meta, _ in rows)

    buckets = schedule(jobs, len(gpus), cost=cost)
    assignments = [
        (gpu, (bucket, mode_dir, model, dtype, trust_remote_code, window_size))
        for gpu, bucket in zip(gpus, buckets)
    ]
    with chat_progress("Highlighting", len(jobs)) as progress:

        def report(spans):
            for row, key, span in spans:
                sentences[row]["hits"][key]["highlight"] = span
            progress.update()

        run_gpu_workers(_worker, assignments, log_dir, report)
