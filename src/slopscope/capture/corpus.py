"""Chat JSONL input, validation and sentence segmentation."""

from __future__ import annotations

import json
import re
import sys
import threading
import warnings
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from slopscope.manifest import atomic_write_json
from slopscope.progress import chat_progress

_TLS = threading.local()
_QUOTED_RE = re.compile(r'["\u201c][^"\u201d]+["\u201d]')
_CLOSING_DELIMS = frozenset('*_])"\u201d\'')


def _get_segmenter(language: str = "en") -> Any:
    cache: dict[str, Any] = getattr(_TLS, "segmenters", None)
    if cache is None:
        cache = {}
        _TLS.segmenters = cache
    seg = cache.get(language)
    if seg is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            import pysbd

        seg = pysbd.Segmenter(language=language, clean=False, char_span=True)
        cache[language] = seg
    return seg


def split_sentences_with_spans(
    text: str,
    *,
    min_words: int = 3,
    language: str = "en",
) -> list[dict[str, Any]]:
    """Split text into sentences via `pysbd` with exact `(char_start, char_end)` slices."""
    if not text or not text.strip():
        return []

    segmenter = _get_segmenter(language)
    results: list[dict[str, Any]] = []

    for pm in re.finditer(r"[^\n]+", text):
        p_start = pm.start()
        para = pm.group(0)
        if not para.strip():
            continue

        raw_spans = [(int(s.start), int(s.end)) for s in segmenter.segment(para)]
        if not raw_spans:
            continue

        adj_spans: list[list[int]] = [[s, e] for s, e in raw_spans]
        for i in range(1, len(adj_spans)):
            prev_e = adj_spans[i - 1][1]
            cur_s, cur_e = adj_spans[i]
            while (
                cur_s < cur_e
                and cur_s == prev_e
                and prev_e > 0
                and not para[prev_e - 1].isspace()
                and para[cur_s] in _CLOSING_DELIMS
            ):
                cur_s += 1
                prev_e += 1
            adj_spans[i - 1][1] = prev_e
            adj_spans[i][0] = cur_s

        for s_rel, e_rel in adj_spans:
            if e_rel <= s_rel:
                continue
            raw_seg = para[s_rel:e_rel]
            ltrim = len(raw_seg) - len(raw_seg.lstrip())
            rtrim = len(raw_seg.rstrip())
            seg = raw_seg[ltrim:rtrim]
            words = seg.split()
            if len(words) < min_words:
                continue
            s_abs = p_start + s_rel + ltrim
            e_abs = p_start + s_rel + rtrim
            has_quotes = any(q in seg for q in ('"', "\u201c", "\u201d"))
            quoted_chars = sum(len(qm.group(0)) for qm in _QUOTED_RE.finditer(seg))
            results.append(
                {
                    "char_start": s_abs,
                    "char_end": e_abs,
                    "word_count": len(words),
                    "has_quotes": has_quotes,
                    "has_asterisks": "*" in seg,
                    "is_dialogue": bool(seg[0] in ('"', "\u201c") or (quoted_chars / max(1, len(seg)) >= 0.45)),
                    "text": seg,
                }
            )

    n = len(results)
    for i, r in enumerate(results):
        r["sent_idx"] = i
        r["n_sents_in_turn"] = n
        r["rel_pos"] = round(i / max(1, n - 1), 4) if n > 1 else 0.5
    return results


# ---------------------------------------------------------------------------
# Single Unified JSONL Record Normalizer & Corpus Compiler
# ---------------------------------------------------------------------------

def _check_fields(obj: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = obj.keys() - allowed
    if unknown:
        raise ValueError(
            f"{where}: unexpected field(s) {', '.join(sorted(unknown))}. "
            f"Allowed fields: {', '.join(sorted(allowed))}."
        )


def validate_chat(rec: Mapping[str, Any], *, prompt: bool = False) -> None:
    """Validate one chat before rendering, scoring or sending it to a rollout endpoint."""
    if not isinstance(rec, Mapping):
        raise TypeError("Expected a JSON object with id and messages")
    _check_fields(rec, {"id", "messages", "group", "source"}, "chat")
    for key in ("id", "group", "source"):
        if key != "id" and key not in rec:
            continue
        if not isinstance(rec.get(key), str) or not rec[key].strip():
            raise ValueError(f"{key} must be a nonempty string")

    messages = rec.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list of {role, content} objects")
    for i, msg in enumerate(messages):
        where = f"messages[{i}]"
        if not isinstance(msg, Mapping) or msg.get("role") not in ("system", "user", "assistant"):
            raise ValueError(f"{where}.role must be system, user or assistant")
        allowed = {"role", "content"}
        if msg["role"] == "assistant":
            allowed.update(("reasoning", "model_id"))
            if not prompt:
                allowed.add("target")
        _check_fields(msg, allowed, where)
        for key in ("content", "reasoning", "model_id"):
            if (key == "content" or key in msg) and not isinstance(msg.get(key), str):
                raise ValueError(f"{where}.{key} must be a string")
        if "target" in msg and not isinstance(msg["target"], bool):
            raise ValueError(f"{where}.target must be a boolean")

    if prompt:
        if messages[-1]["role"] != "user":
            raise ValueError("--prompts chats must end with a user message")
    elif not any(m["role"] == "assistant" for m in messages):
        raise ValueError("Expected an assistant reply. For new replies use --prompts with --endpoint.")
    elif any("target" in m for m in messages) and not any(m.get("target") for m in messages):
        raise ValueError("Mark at least one assistant reply with target: true or omit all target flags")


def read_chats(paths: Iterable[Path], *, prompts: bool = False) -> Iterator[dict[str, Any]]:
    """Read the same chat schema everywhere, reporting file and line before capture."""
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as rows:
            for lineno, line in enumerate(rows, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    validate_chat(rec, prompt=prompts)
                    if rec["id"] in seen:
                        raise ValueError(f"duplicate id {rec['id']!r}")
                    seen.add(rec["id"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                yield rec


def normalize_record(
    rec: Mapping[str, Any],
    *,
    default_source: str = "target",
    min_words: int = 3,
) -> dict[str, Any] | None:
    """Compile a chat into the target sentences and context needed by capture."""
    validate_chat(rec)
    raw = rec["messages"]
    targets = {i for i, m in enumerate(raw) if m.get("target")}
    if not targets:
        targets = {max(i for i, m in enumerate(raw) if m["role"] == "assistant")}

    messages = []
    n_sentences = 0
    for i, m in enumerate(raw):
        msg = dict(m)
        if i in targets:
            sentences = split_sentences_with_spans(m["content"], min_words=min_words)
            if sentences:
                msg.update(sentences=sentences, turn_idx=i, model_id=m.get("model_id", ""))
                n_sentences += len(sentences)
        messages.append(msg)

    if not n_sentences:
        return None
    return {
        "job_id": rec["id"],
        "group": rec.get("group", rec["id"]),
        "source": rec.get("source", default_source),
        "messages": messages,
        "n_target_sentences": n_sentences,
    }


def count_chats(paths: list[Path]) -> int | None:
    """Count nonblank rows cheaply. Pipes can only be read once."""
    total = 0
    for path in paths:
        if not path.is_file():
            return None
        with path.open(encoding="utf-8") as rows:
            total += sum(1 for line in rows if line.strip())
    return total


def _compiled_rows(path: Path) -> dict[str, dict]:
    """Only newline-terminated rows survived a complete write, including after Ctrl+C."""
    jobs = {}
    if path.is_file():
        with path.open("rb") as rows:
            for line in rows:
                if line.endswith(b"\n"):
                    job = json.loads(line)
                    jobs[job["job_id"]] = job
    return jobs


def _matches_chat(job: dict, rec: dict, default_source: str, min_words: int) -> bool:
    if (
        job.get("min_words", 3) != min_words
        or job["source"] != rec.get("source", default_source)
        or job["group"] != rec.get("group", rec["id"])
        or len(job["messages"]) != len(rec["messages"])
    ):
        return False
    for saved, raw in zip(job["messages"], rec["messages"]):
        # Strip only the compiler's additions. Preserve target flags and reasoning.
        message = {k: v for k, v in saved.items() if k not in ("sentences", "turn_idx")}
        if message.get("model_id") == "" and "model_id" not in raw:
            del message["model_id"]
        if message != raw:
            return False
    return True


def compile_corpus_jsonl(
    input_paths: Iterable[Path],
    out_dir: Path,
    *,
    default_source: str = "target",
    min_words: int = 3,
) -> dict[str, Any]:
    """Compile one or more raw JSONL files into standardized `compiled_jobs.jsonl`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_path = out_dir / "compiled_jobs.jsonl"

    records_read = 0
    jobs_written = 0
    records_skipped = 0
    target_sentences = 0
    groups: set[str] = set()
    source_sentences: Counter[str] = Counter()
    model_sentences: Counter[str] = Counter()

    paths = list(input_paths)
    partial = jobs_path.with_suffix(".partial.jsonl")
    saved = _compiled_rows(jobs_path)
    interrupted = _compiled_rows(partial)
    records = read_chats(paths)
    reuse = {}
    rewrite = True
    if saved or interrupted:
        # Check the current input order and schema before trusting cached work.
        records = list(records)
        for rec in records:
            key = rec["id"]
            job = interrupted.get(key, saved.get(key))
            if job is not None and _matches_chat(job, rec, default_source, min_words):
                reuse[key] = job
        pending = len(records) - len(reuse)
        rewrite = bool(interrupted or pending or list(reuse) != list(saved))
        if reuse:
            print(f"Reusing {len(reuse):,} compiled chats · {pending:,} left to compile", file=sys.stderr)
    else:
        pending = count_chats(paths)

    output = partial.open("w", encoding="utf-8") if rewrite else nullcontext()
    with output as fout, chat_progress("Compiling", pending) as bar:
        for rec in records:
            records_read += 1
            job = reuse.get(rec["id"])
            if job is None:
                job = normalize_record(rec, default_source=default_source, min_words=min_words)
                bar.update()
            if job is None:
                records_skipped += 1
                continue
            if fout is not None:
                job["min_words"] = min_words
                fout.write(json.dumps(job, ensure_ascii=False) + "\n")
            jobs_written += 1
            target_sentences += job["n_target_sentences"]
            groups.add(job["group"])
            source_sentences[job["source"]] += job["n_target_sentences"]
            for msg in job["messages"]:
                if msg.get("sentences"):
                    model_sentences[msg["model_id"] or "(unspecified)"] += len(msg["sentences"])

    if rewrite:
        partial.replace(jobs_path)

    summary = {
        "records_read": records_read,
        "records_reused": len(reuse),
        "jobs_written": jobs_written,
        "records_skipped": records_skipped,
        "target_sentences": target_sentences,
        "n_groups": len(groups),
        "source_sentences": dict(source_sentences),
        "top_model_sentences": model_sentences.most_common(20),
        "jobs_path": str(jobs_path),
    }
    atomic_write_json(out_dir / "compile_stats.json", summary)
    return summary
