"""Tokenize once, co-locate replies to the same prompt, and balance work across GPUs."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from operator import attrgetter
from typing import Any, TypeVar

from slopscope.models import render_chat_tokens
from slopscope.progress import chat_progress

T = TypeVar("T")


@dataclass
class Window:
    messages: list[dict]
    targets: set[int]
    ids: array


@dataclass
class Entry:
    # Identical inputs and targets need one forward pass, but one output per original ID.
    jobs: list[dict]
    windows: list[Window] = field(default_factory=list)
    error: str | None = None

    @property
    def tokens(self) -> int:
        return sum(len(w.ids) for w in self.windows)


@dataclass
class PromptGroup:
    entries: list[Entry]
    prefix: list[int] = field(default_factory=list)

    @property
    def cost(self) -> int:
        return sum(e.tokens for e in self.entries) - len(self.prefix) * (len(self.entries) - 1)


def build_windows(
    msgs: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_tokens: int = 8192,
    overlap_turns: int = 4,
    allow_lossy_windowing: bool = False,
) -> tuple[list[Window], dict[str, Any]]:
    """Build token-budgeted windows covering target turns (failing loudly on overflow by default)."""
    tset_all = {i for i, m in enumerate(msgs) if m.get("sentences")}
    if not msgs or not tset_all:
        return [], {"lossy_windows": 0, "dropped_context_turns": 0}

    ids = render_chat_tokens(tokenizer, msgs)
    full_len = len(ids)
    if full_len <= max_tokens:
        return [Window(msgs, tset_all, array("I", ids))], {"lossy_windows": 0, "dropped_context_turns": 0}
    if not allow_lossy_windowing:
        raise ValueError(
            f"Sequence length {full_len} exceeds max_tokens={max_tokens}. "
            "Increase --max-tokens or pass --allow-lossy-windowing."
        )

    sys_msg = [msgs[0]] if msgs[0]["role"] == "system" else []
    body = msgs[len(sys_msg) :]

    def _est(m: dict[str, Any]) -> int:
        txt = f"{m.get('content') or ''}\n{m.get('reasoning') or ''}"
        return len(tokenizer.encode(txt, add_special_tokens=False)) + 16

    sys_len = _est(sys_msg[0]) if sys_msg else 0
    body_lens = [_est(m) for m in body]
    budget = max(256, max_tokens - sys_len - 128)

    windows: list[Window] = []
    done_body: set[int] = set()
    dropped = 0
    cur = 0

    while cur < len(body):
        while cur < len(body) and (cur in done_body or not body[cur].get("sentences")):
            cur += 1
        if cur >= len(body):
            break
        if body_lens[cur] > budget:
            raise ValueError(f"Target turn {cur} (~{body_lens[cur]} tokens) exceeds max_tokens={max_tokens}.")

        ctx_start, ctx_used = cur, 0
        while (
            ctx_start > 0
            and (cur - ctx_start) < max(overlap_turns, 6)
            and ctx_used + body_lens[ctx_start - 1] <= budget - body_lens[cur]
        ):
            ctx_start -= 1
            ctx_used += body_lens[ctx_start]
        dropped += ctx_start

        used, end = ctx_used, cur
        while end < len(body) and (end == cur or used + body_lens[end] <= budget):
            used += body_lens[end]
            end += 1

        w_msgs = [*sys_msg, *body[ctx_start:end]]
        tset = {
            len(sys_msg) + (bi - ctx_start)
            for bi in range(cur, end)
            if bi not in done_body and body[bi].get("sentences")
        }
        done_body.update(bi for bi in range(cur, end) if body[bi].get("sentences"))
        if tset:
            ids = render_chat_tokens(tokenizer, w_msgs)
            if len(ids) > max_tokens:
                raise ValueError(f"Constructed window exceeds max_tokens={max_tokens}.")
            windows.append(Window(w_msgs, tset, array("I", ids)))
        cur = end

    return windows, {"lossy_windows": len(windows), "dropped_context_turns": dropped}


def _shared_prefix(entries: list[Entry], tokenizer: Any) -> list[int]:
    """Never infer reusable tokens from message identity alone. Templates can rewrite history."""
    if len(entries) < 2 or any(len(e.windows) != 1 for e in entries):
        return []
    first = entries[0].windows[0]
    context = first.messages[: min(first.targets)]
    if not context:
        return []
    try:
        prefix = render_chat_tokens(tokenizer, context, add_generation_prompt=True)
    except (RuntimeError, ValueError, TypeError):
        # Some templates only render complete chats.
        return []
    for entry in entries:
        ids = entry.windows[0].ids
        n = next((i for i, (a, b) in enumerate(zip(prefix, ids)) if a != b), min(len(ids), len(prefix)))
        prefix = prefix[:n]
    return prefix


def plan_capture(jobs, completed, tokenizer, *, max_tokens, allow_lossy_windowing):
    """Group before scheduling. Completed jobs count towards progress but never populate a cache."""
    groups = {}
    for job in jobs:
        messages = job["messages"]
        key = tuple((m["role"], m["content"], m.get("reasoning"), bool(m.get("sentences"))) for m in messages)
        first = next((i for i, m in enumerate(key) if m[3]), 0)
        # Standalone replies have no shared prompt. Spread distinct ones across workers.
        prompt = key[:first] if first else key
        unique = groups.setdefault(prompt, {})
        if job["job_id"] not in completed:
            unique.setdefault(key, Entry([])).jobs.append(job)

    plan = []
    pending = sum(map(len, groups.values()))
    with chat_progress("Tokenizing", pending) as bar:
        for unique in groups.values():
            if not unique:
                continue
            entries = list(unique.values())
            for entry in entries:
                try:
                    entry.windows, _ = build_windows(
                        entry.jobs[0]["messages"],
                        tokenizer,
                        max_tokens=max_tokens,
                        allow_lossy_windowing=allow_lossy_windowing,
                    )
                    if not entry.windows:
                        raise ValueError("No windows with target sentences")
                except Exception as exc:  # noqa: BLE001 - isolate tokenizer errors to this chat.
                    entry.error = f"{type(exc).__name__}: {exc}"
                bar.update()
            plan.append(PromptGroup(entries, _shared_prefix(entries, tokenizer)))
    return plan, len(groups)


def schedule(groups: list[T], n_workers: int, *, cost=attrgetter("cost")) -> list[list[T]]:
    """Place the largest remaining job on the worker with the least assigned work."""
    buckets = [[] for _ in range(min(n_workers, len(groups)))]
    loads = [0] * len(buckets)
    for group in sorted(groups, key=cost, reverse=True):
        i = loads.index(min(loads))
        buckets[i].append(group)
        loads[i] += max(1, cost(group))
    return buckets
