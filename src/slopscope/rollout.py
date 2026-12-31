"""Generate completed chat JSONL from prompt chats via OpenAI-compatible endpoints."""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from slopscope.capture.corpus import read_chats

_TLS = threading.local()


def _session(api_key: str | None = None) -> requests.Session:
    s = getattr(_TLS, "http", None)
    if s is None:
        s = requests.Session()
        if api_key:
            s.headers["Authorization"] = f"Bearer {api_key}"
        adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        _TLS.http = s
    return s


def generate_rollouts(
    *,
    prompts_jsonl: Path,
    out_jsonl: Path,
    vllm_urls: list[str],
    model_name: str,
    n_samples: int = 1,
    temperature: float = 0.9,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    workers: int = 16,
    api_key: str | None = None,
    source_label: str = "target",
    seed: int = 42,
    limit: int | None = None,
) -> dict[str, Any]:
    """Generate K rollouts per prompt across one or more OpenAI-compatible endpoints (resumable)."""
    if not vllm_urls:
        raise ValueError("At least one endpoint URL is required")

    rows = list(itertools.islice(read_chats([prompts_jsonl], prompts=True), limit))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    incomplete_jsonl = out_jsonl.with_name(out_jsonl.stem + ".incomplete.jsonl")
    done_ids = {r["id"] for r in read_chats([out_jsonl])} if out_jsonl.exists() else set()

    stride = max(1000, int(n_samples))
    todo: list[tuple[int, dict[str, Any]]] = []
    for idx, r in enumerate(rows):
        pid = r["id"]
        for k in range(n_samples):
            rid = pid if n_samples == 1 else f"{pid}::s{k}"
            if rid not in done_ids:
                todo.append((idx * stride + k, {**r, "_rid": rid}))

    if not todo:
        return {
            "total_prompts": len(rows),
            "todo": 0,
            "written": 0,
            "incomplete": 0,
            "errors": 0,
            "out_jsonl": str(out_jsonl),
        }

    clean_urls = [u.rstrip("/") for u in vllm_urls]
    url_cycle = itertools.cycle(clean_urls)
    url_lock = threading.Lock()

    def _next_url() -> str:
        with url_lock:
            return next(url_cycle)

    def _run_one(item: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None, bool]:
        seed_off, rec = item
        base_url = _next_url()
        msgs = rec["messages"]
        endpoint = f"{base_url}/chat/completions" if not base_url.endswith("/completions") else base_url
        base_body: dict[str, Any] = {
            "model": model_name,
            "messages": [{k: v for k, v in msg.items() if k != "model_id"} for msg in msgs],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed + seed_off,
        }
        sess = _session(api_key)
        for att in range(5):
            try:
                r = sess.post(endpoint, json=base_body, timeout=300)
                if r.status_code in (429, 502, 503) and att < 4:
                    time.sleep(0.5 * (att + 1))
                    continue
                r.raise_for_status()
                ch = r.json()["choices"][0]
                msg = ch.get("message") or {}
                # Translate the endpoint's structured fields once, at ingestion.
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
                finish_reason = ch.get("finish_reason")
                is_incomplete = bool(finish_reason == "length" or not content.strip())

                asst_msg = {"role": "assistant", "content": content, "model_id": model_name}
                if reasoning:
                    asst_msg["reasoning"] = reasoning
                record = {
                    "id": rec["_rid"],
                    "group": rec.get("group", rec["id"]),
                    "source": rec.get("source", source_label),
                    "messages": [*msgs, asst_msg],
                }
                return record, None, is_incomplete
            except (requests.RequestException, ValueError, LookupError, TypeError, AttributeError) as e:
                if att == 4:
                    return None, f"{rec['_rid']}: {e}", False
                time.sleep(0.5 * (att + 1))
        return None, f"{rec['_rid']}: exhausted retries", False

    t0 = time.monotonic()
    written = incomplete = errors = 0
    total = len(rows) * n_samples
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex,
        tqdm(
            total=total,
            initial=total - len(todo),
            desc="Generating",
            unit=" replies",
            ncols=88,
        ) as progress,
    ):
        futs = [ex.submit(_run_one, it) for it in todo]
        for fut in concurrent.futures.as_completed(futs):
            res, err, is_inc = fut.result()
            if res is not None:
                target_file = incomplete_jsonl if is_inc else out_jsonl
                with target_file.open("a", encoding="utf-8") as fo:
                    fo.write(json.dumps(res, ensure_ascii=False) + "\n")
                if is_inc:
                    incomplete += 1
                else:
                    written += 1
            else:
                errors += 1
                tqdm.write(f"[rollout] WARN {err}", file=sys.stderr)
            progress.set_postfix_str(
                f"incomplete={incomplete:,} errors={errors:,}",
                refresh=False,
            )
            progress.update()

    return {
        "total_prompts": len(rows),
        "todo": len(todo),
        "written": written,
        "incomplete": incomplete,
        "errors": errors,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "out_jsonl": str(out_jsonl),
    }
