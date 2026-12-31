"""Model-agnostic sentence activation extractor with HuggingFace PyTorch forward hooks.

Supports standard `AutoModelForCausalLM` and multimodal `AutoModelForImageTextToText` checkpoints
(including `google/gemma-4-31b-it`, Gemma 3, Llama, Qwen, Mistral, GLM, and DeepSeek) with
resumable safetensors sharding and optional multi-GPU worker parallelism.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from textwrap import shorten
from typing import Any

import torch
from safetensors.torch import save_file

from slopscope.manifest import atomic_write_json
from slopscope.models import SentenceReader, load_model_and_tokenizer, load_tokenizer, special_tokens
from slopscope.workers import run_gpu_workers

from .plan import PromptGroup, plan_capture, schedule
from .progress import CaptureProgress
from .spans import align_messages_with_exact_spans

# ---------------------------------------------------------------------------
# Resumable Safetensors Shard Writer (Supports Worker-Prefixed Shards)
# ---------------------------------------------------------------------------


class ActivationShardWriter:
    """Streams captured sentence activations into atomic, resumable safetensors shards."""

    def __init__(
        self,
        out_dir: Path,
        *,
        layers: list[int],
        hidden_size: int,
        model_id: str = "",
        skip_first_token: bool = True,
        control_tokens: list[str] | None = None,
        shard_size: int = 512,
        shard_prefix: str = "",
    ):
        self.out_dir = out_dir
        self.shards_dir = out_dir / "shards"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = out_dir / "sentences_meta.jsonl"
        self.done_path = out_dir / "completed_jobs.jsonl"
        self.fail_path = out_dir / "failed_jobs.jsonl"
        self.manifest_path = out_dir / "manifest.json"
        self.shard_size = shard_size
        self.shard_prefix = shard_prefix

        existing_shards = sorted(self.shards_dir.glob("shard_*.safetensors"))
        manifest_doc = {
            "schema": "slopscope-activations/1",
            "model_id": model_id,
            "layers": [int(L) for L in layers],
            "hidden_size": int(hidden_size),
            "skip_first_token": bool(skip_first_token),
            "special_tokens": control_tokens or [],
        }
        if self.manifest_path.is_file() and existing_shards:
            old = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            checks = [
                ("layers", [int(x) for x in old.get("layers", [])], manifest_doc["layers"]),
                ("hidden_size", int(old.get("hidden_size", -1)), manifest_doc["hidden_size"]),
                ("model_id", str(old.get("model_id", "")), manifest_doc["model_id"]),
            ]
            bad = [f"{k}: existing={a!r} vs new={b!r}" for k, a, b in checks if a != b]
            if bad:
                raise ValueError(
                    f"Cannot resume activation capture in {out_dir} with incompatible settings: "
                    + "; ".join(bad)
                )
        else:
            atomic_write_json(self.manifest_path, manifest_doc, indent=2)

        plain_shards = [s for s in existing_shards if s.stem.removeprefix("shard_").isdigit()]
        self.next_shard_id = int(plain_shards[-1].stem.removeprefix("shard_")) + 1 if plain_shards else 0

        self.means: list[torch.Tensor] = []
        self.buf_meta: list[dict[str, Any]] = []
        self.buf_jobs: list[dict[str, Any]] = []
        self.buf_count = 0

    def add_job_results(
        self,
        job_record: dict[str, Any],
        means: list[torch.Tensor],
        metas: list[dict[str, Any]],
    ) -> None:
        if job_record.get("error") is None and metas:
            self.means.extend(means)
            self.buf_meta.extend(metas)
            self.buf_count += len(metas)
        self.buf_jobs.append(job_record)
        if self.buf_count >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buf_jobs and self.buf_count == 0:
            return
        if self.buf_count > 0:
            sid_num = self.next_shard_id
            sid_val: int | str = f"{self.shard_prefix}_{sid_num:05d}" if self.shard_prefix else sid_num
            tag = f"{self.shard_prefix}_{sid_num:05d}" if self.shard_prefix else f"{sid_num:05d}"
            shard_file = self.shards_dir / f"shard_{tag}.safetensors"
            tmp_file = self.shards_dir / f".shard_{tag}.safetensors.tmp"
            save_file(
                {"mean": torch.cat(self.means, dim=0)},
                str(tmp_file),
            )
            os.replace(tmp_file, shard_file)

            with self.meta_path.open("a", encoding="utf-8") as mf:
                for row_idx, m in enumerate(self.buf_meta):
                    m["shard_id"] = sid_val
                    m["row_idx"] = row_idx
                    mf.write(json.dumps(m, ensure_ascii=False) + "\n")
            self.next_shard_id += 1

        with (
            self.done_path.open("a", encoding="utf-8") as df,
            self.fail_path.open("a", encoding="utf-8") as ff,
        ):
            for jr in self.buf_jobs:
                if jr.get("error") is None:
                    df.write(json.dumps(jr, ensure_ascii=False) + "\n")
                else:
                    ff.write(json.dumps(jr, ensure_ascii=False) + "\n")

        self.means.clear()
        self.buf_meta.clear()
        self.buf_jobs.clear()
        self.buf_count = 0


# ---------------------------------------------------------------------------
# Multi-GPU Worker Sharding & Single-Worker Capture Driver
# ---------------------------------------------------------------------------


def _committed_rows(path: Path):
    """A killed worker may leave a partial JSON line at the end of a log."""
    if path.is_file():
        with path.open("rb") as rows:
            for line in rows:
                if line.endswith(b"\n") and line.strip():
                    yield line, json.loads(line)


def _merge_worker_outputs(worker_dirs: list[Path], out_dir: Path, *, recovering=False) -> int:
    """Publish shards first, then metadata, then the completion log that makes jobs resumable."""
    out_shards = out_dir / "shards"
    out_shards.mkdir(parents=True, exist_ok=True)
    dest_mp = out_dir / "manifest.json"
    done = out_dir / "completed_jobs.jsonl"
    known = {row["job_id"] for _, row in _committed_rows(done)}
    for wdir in worker_dirs:
        worker_mp = wdir / "manifest.json"
        if not worker_mp.is_file():
            continue
        if not dest_mp.is_file():
            atomic_write_json(dest_mp, json.loads(worker_mp.read_text()))
        for sf in sorted((wdir / "shards").glob("shard_*.safetensors")):
            target = out_shards / sf.name
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite a previous activation shard: {target}")
            sf.rename(target)
        pending = {
            row["job_id"]: line
            for line, row in _committed_rows(wdir / done.name)
            if row["job_id"] not in known
        }
        for fname in ("sentences_meta.jsonl", "failed_jobs.jsonl"):
            src = wdir / fname
            if not src.is_file():
                continue
            with (out_dir / fname).open("ab") as fo:
                if recovering:
                    # The worker writes completion records only after all corresponding
                    # metadata is on disk. Discard any uncommitted tail for a clean retry.
                    for line, row in _committed_rows(src):
                        if fname == "failed_jobs.jsonl" or row["job_id"] in pending:
                            fo.write(line)
                else:
                    with src.open("rb") as fi:
                        shutil.copyfileobj(fi, fo)
        with done.open("ab") as fo:
            fo.writelines(pending.values())
        known.update(pending)
    return len(list(out_shards.glob("shard_*.safetensors")))


def _recover_workers(out_dir: Path, model_id: str, layers: list[int] | None) -> list[int] | None:
    """Finish the merge if an earlier multi-GPU run stopped before its workers joined."""
    for root in sorted(out_dir.glob(".slopscope_workers_*")):
        workers = sorted(root.glob("gpu_*"))
        if not workers:
            continue
        for worker in workers:
            path = worker / "manifest.json"
            if not path.exists():
                continue
            doc = json.loads(path.read_text())
            if doc["model_id"] != model_id or (layers is not None and doc["layers"] != layers):
                raise ValueError(f"Cannot resume incompatible capture workers in {root}")
            layers = doc["layers"]
        _merge_worker_outputs(workers, out_dir, recovering=True)
        # Keep the original logs for inspection if the run was interrupted during a flush.
        archive = out_dir / "logs" / root.name.removeprefix(".")
        archive.parent.mkdir(exist_ok=True)
        root.rename(archive)
    return layers


def _make_sentence_meta(
    sdict: dict[str, Any],
    *,
    seq_len: int,
    ms: int,
    me: int,
    es: int,
    ee: int,
    message: dict[str, Any],
) -> dict[str, Any]:
    return {
        "turn_idx": message["turn_idx"],
        "window_tokens": seq_len,
        "sent_idx": sdict["sent_idx"],
        "n_sents_in_turn": sdict["n_sents_in_turn"],
        "rel_pos": sdict["rel_pos"],
        "word_count": sdict["word_count"],
        "is_dialogue": sdict["is_dialogue"],
        "has_quotes": sdict["has_quotes"],
        "has_asterisks": sdict["has_asterisks"],
        "tok_start": ms,
        "tok_end": me,
        "exact_tok_start": es,
        "exact_tok_end": ee,
        "text": sdict["text"],
    }


def _store_mean(_layer: int, means: torch.Tensor) -> torch.Tensor:
    return means.to(dtype=torch.float16, device="cpu")


def _release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cache_fallback(job_id: str, stage: str, exc: Exception | None = None) -> dict:
    error = f"{type(exc).__name__}: {exc}" if exc is not None else "Decoder returned no KV cache"
    return {"cache_fallback": {"job_id": job_id, "stage": stage, "error": error}}


def _capture_group(group: PromptGroup, reader: SentenceReader, tokenizer, writer, report, skip_first_token):
    """One immutable prompt per group. Only the current reply's pooled vectors stay resident."""
    prefix = None
    cached_replies = 0
    for index, entry in enumerate(group.entries):
        start = time.monotonic()
        job = entry.jobs[0]
        error = entry.error
        means = []
        metadata = []
        if index == 0 and group.prefix and reader.supports_cache:
            try:
                prefix = reader.prefill(group.prefix)
                report({"processed_tokens": len(group.prefix)})
                if prefix is None:
                    report(_cache_fallback(job["job_id"], "prefill"))
            except Exception as exc:  # noqa: BLE001 - optional cache errors must allow a full pass.
                report(_cache_fallback(job["job_id"], "prefill", exc))
            if prefix is None:
                _release_memory()

        try:
            for window in entry.windows:
                ids = window.ids.tolist()
                if len(ids) < 2:
                    raise ValueError(f"Window too short ({len(ids)} tokens)")
                aligned = align_messages_with_exact_spans(
                    window.messages, window.targets, ids, tokenizer, skip_first_token=skip_first_token
                )
                if not aligned:
                    raise ValueError("Aligned 0 target sentences in window")
                spans = [ms for ms, _, _, _ in aligned]
                if prefix is not None:
                    try:
                        pooled = reader.read(ids, spans, _store_mean, prefix=prefix)
                    except Exception as exc:  # noqa: BLE001 - retry any decoder cache failure once.
                        # A cache may not support branching, or may push a long chat over VRAM.
                        prefix = None
                        report(_cache_fallback(job["job_id"], "reply", exc))
                    if prefix is None:
                        _release_memory()
                if prefix is None:
                    pooled = reader.read(ids, spans, _store_mean)
                if prefix is not None:
                    cached_replies += 1
                    if cached_replies == 2:
                        report({"cached_prompts": 1})
                report({"processed_tokens": len(ids) - (len(prefix.ids) if prefix else 0)})
                means.append(torch.stack([pooled[layer] for layer in reader.indices], dim=1))
                for (ms, me), (es, ee), message, sentence in aligned:
                    metadata.append(
                        _make_sentence_meta(
                            sentence,
                            seq_len=len(ids),
                            ms=ms,
                            me=me,
                            es=es,
                            ee=ee,
                            message=message,
                        )
                    )
            expected = job["n_target_sentences"]
            if not error and len(metadata) != expected:
                raise ValueError(f"Incomplete sentence capture: aligned {len(metadata)}/{expected}")
        except Exception as exc:  # noqa: BLE001 - record failed jobs and keep the worker running.
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, torch.OutOfMemoryError):
                prefix = None

        if error:
            means.clear()
            metadata.clear()
            report({"message": f"[capture] {job['job_id']}: {shorten(error, width=110)}"})
            _release_memory()

        for original in entry.jobs:
            # Shard assignment mutates each metadata row. Make fresh rows for every duplicate.
            rows = [
                {
                    **row,
                    "job_id": original["job_id"],
                    "group": original["group"],
                    "source": original["source"],
                    "model_id": original["messages"][row["turn_idx"]].get("model_id", ""),
                }
                for row in metadata
            ]
            writer.add_job_results(
                {
                    "job_id": original["job_id"],
                    "source": original["source"],
                    "n_sents": len(rows),
                    "tokens": entry.tokens,
                    "elapsed_s": round(time.monotonic() - start, 2),
                    "error": error,
                },
                means,
                rows,
            )
        count = len(entry.jobs)
        report(
            {
                "completed": count if not error else 0,
                "errors": count if error else 0,
                "tokens": entry.tokens * count if not error else 0,
                "sentences": len(metadata) * count,
            }
        )


def _capture(
    groups,
    model,
    tokenizer,
    out_dir,
    report,
    *,
    model_id,
    layers,
    skip_first_token,
    shard_size,
    shard_prefix="",
):
    reader = SentenceReader(model, layers)
    hidden_size = reader.config.hidden_size
    report(
        {
            "layers": reader.indices,
            "loaded": f"[capture] loaded {model_id} (layers={reader.path}[{len(reader.layers)}], "
            f"hooked={reader.indices[0]}..{reader.indices[-1]} ({len(reader.indices)}), "
            f"hidden={hidden_size}, attention={reader.backend})",
        }
    )
    writer = ActivationShardWriter(
        out_dir=out_dir,
        layers=reader.indices,
        hidden_size=hidden_size,
        model_id=model_id,
        skip_first_token=skip_first_token,
        control_tokens=special_tokens(tokenizer),
        shard_size=shard_size,
        shard_prefix=shard_prefix,
    )
    # Each worker processes one entry at a time until its bucket is empty.
    report({"inflight": 1})
    try:
        for group in groups:
            _capture_group(group, reader, tokenizer, writer, report, skip_first_token)
    finally:
        writer.flush()
        report({"inflight": -1})


def _worker(report, groups, out_dir, model_opts, capture_opts):
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    model, tokenizer = load_model_and_tokenizer(capture_opts["model_id"], device_map={"": 0}, **model_opts)
    _capture(groups, model, tokenizer, out_dir, report, **capture_opts)


def _capture_multi_gpu(buckets, gpus, out_dir, progress, model_opts, capture_opts):
    """Each worker owns its shards until they are merged here or on the next resume."""
    base_n = len(list((out_dir / "shards").glob("shard_*.safetensors")))
    tmp_root = Path(tempfile.mkdtemp(prefix=".slopscope_workers_", dir=out_dir))
    assignments = []
    for i, (gpu, bucket) in enumerate(zip(gpus, buckets)):
        path = tmp_root / f"gpu_{gpu}"
        opts = {**capture_opts, "shard_prefix": f"b{base_n:04d}w{i}"}
        assignments.append((gpu, (bucket, path, model_opts, opts)))
    run_gpu_workers(_worker, assignments, progress.log_dir, progress.update)
    _merge_worker_outputs(sorted(tmp_root.glob("gpu_*")), out_dir)
    shutil.rmtree(tmp_root)


def extract_activations(
    *,
    model_id: str,
    jobs_path: Path,
    out_dir: Path,
    layers: list[int] | None = None,
    dtype: str = "bfloat16",
    device_map: str | dict[str, Any] = "auto",
    trust_remote_code: bool = False,
    sources: set[str] | None = None,
    limit: int | None = None,
    max_tokens: int = 8192,
    shard_size: int = 512,
    skip_first_token: bool = True,
    allow_lossy_windowing: bool = False,
    gpus: list[int] | None = None,
) -> dict[str, Any]:
    """Write one mean activation vector per sentence and layer."""
    jobs = [json.loads(line) for line in jobs_path.open("r", encoding="utf-8") if line.strip()]
    if sources is not None:
        jobs = [j for j in jobs if j.get("source") in sources]
    if limit is not None:
        jobs = jobs[:limit]

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.json"
    if layers is None and manifest.is_file():
        layers = json.loads(manifest.read_text(encoding="utf-8")).get("layers") or None
    layers = _recover_workers(out_dir, model_id, layers)

    completed = {}
    previous_sentences = 0
    log = out_dir / "completed_jobs.jsonl"
    if log.is_file():
        requested = {j["job_id"] for j in jobs}
        with log.open(encoding="utf-8") as f:
            for row in map(json.loads, filter(str.strip, f)):
                if row["job_id"] in requested and row["job_id"] not in completed:
                    completed[row["job_id"]] = row.get("tokens", 0)
                    previous_sentences += row.get("n_sents", 0)

    model_opts = {"dtype": dtype, "trust_remote_code": trust_remote_code}
    capture_opts = {
        "model_id": model_id,
        "layers": layers,
        "skip_first_token": skip_first_token,
        "shard_size": shard_size,
    }
    multi = gpus and len(gpus) > 1
    todo = len(jobs) - len(completed)
    if completed:
        print(
            f"Resuming capture · {len(completed):,}/{len(jobs):,} jobs saved · {todo:,} remaining",
            file=sys.stderr,
        )
    tokenizer = None
    if todo and multi:
        tokenizer = load_tokenizer(model_id, trust_remote_code=trust_remote_code)
    elif todo:
        if gpus and device_map == "auto":
            device_map = {"": f"cuda:{gpus[0]}"} if torch.cuda.is_available() else "cpu"
        model, tokenizer = load_model_and_tokenizer(model_id, device_map=device_map, **model_opts)

    groups, n_prompts = plan_capture(
        jobs, completed, tokenizer, max_tokens=max_tokens, allow_lossy_windowing=allow_lossy_windowing
    )
    buckets = schedule(groups, len(gpus) if gpus else 1)
    pending_tokens = sum(e.tokens * len(e.jobs) for g in groups for e in g.entries)
    progress = CaptureProgress(len(jobs), n_prompts, completed, pending_tokens, out_dir / "logs")
    try:
        if buckets and multi:
            _capture_multi_gpu(buckets, gpus, out_dir, progress, model_opts, capture_opts)
        elif buckets:
            _capture(buckets[0], model, tokenizer, out_dir, progress.update, **capture_opts)
    finally:
        progress.close()
    counts = progress.counts
    return {
        "jobs": len(jobs),
        "todo": todo,
        "prompts": n_prompts,
        "resumed": progress.resumed,
        "completed": progress.resumed + counts["completed"],
        "sentences": previous_sentences + counts["sentences"],
        "tokens": progress.previous_tokens + counts["tokens"],
        "total_tokens": progress.total_tokens,
        "processed_tokens": counts["processed_tokens"],
        "cached_prompts": counts["cached_prompts"],
        "cache_fallbacks": counts["cache_fallbacks"],
        "tokens_per_second": round(progress.rate, 1),
        "duplicates": todo - sum(len(group.entries) for group in groups),
        "errors": counts["errors"],
        "shards": len(list((out_dir / "shards").glob("shard_*.safetensors"))),
        "layers": progress.layers or layers or [],
        "gpus": gpus[: len(buckets)] if gpus else [],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
