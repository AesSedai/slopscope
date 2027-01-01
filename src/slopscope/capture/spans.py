"""Chat template rendering and BPE-drift-free character-to-token span alignment.

Shared across activation capture (`discover` / `audit`), batch `score`, and HTTP `score --serve`.
Uses fast-tokenizer `return_offsets_mapping=True` when available, with prefix-decode binary search
as a fallback for slow tokenizers or token boundaries that change on re-encoding.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from slopscope.models.chat import render_chat_tokens

from .corpus import normalize_record


@dataclass(frozen=True)
class ResolvedRecord:
    """Resolved token sequence and aligned sentence spans for one chat."""

    input_ids: list[int]
    meas_spans: list[tuple[int, int]]
    exact_spans: list[tuple[int, int]]
    sentences: list[dict[str, Any]]
    excluded_short: bool = False


def map_char_spans_to_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    char_spans: list[tuple[int, int, str]],
    *,
    decoded_text: str | None = None,
) -> list[tuple[int, int]]:
    """Map character offsets in decoded `token_ids` onto `[tok_start, tok_end)` index ranges."""
    n = len(token_ids)
    if n == 0 or not char_spans:
        return []

    text = decoded_text if decoded_text is not None else tokenizer.decode(token_ids, skip_special_tokens=False)

    # Some fast tokenizers cannot supply usable offsets. Fall back to decoding prefixes.
    if getattr(tokenizer, "is_fast", False) and callable(tokenizer):
        with suppress(LookupError, TypeError, ValueError, RuntimeError):
            enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            if list(enc["input_ids"]) == token_ids:
                offs = enc["offset_mapping"]
                total_chars = len(text)
                fast_out: list[tuple[int, int]] = []
                for cs, ce, _ in char_spans:
                    if cs >= total_chars or ce <= 0 or ce <= cs:
                        continue
                    ts = next((i for i, (_a, b) in enumerate(offs) if b > cs), n)
                    while 0 < ts < n and offs[ts - 1] == offs[ts] and offs[ts][1] > offs[ts][0]:
                        ts -= 1
                    te = next((i + 1 for i in range(ts, n) if offs[i][1] >= ce), n)
                    while te < n and offs[te] == offs[te - 1] and offs[te - 1][1] > offs[te - 1][0]:
                        te += 1
                    if te > ts:
                        fast_out.append((ts, te))
                return fast_out

    # Fallback: monotonic prefix-decode binary search (handles arbitrary token boundaries)
    cache: dict[int, int] = {0: 0, n: len(text)}

    def _pref_len(k: int) -> int:
        v = cache.get(k)
        if v is None:
            v = len(tokenizer.decode(token_ids[:k], skip_special_tokens=False))
            cache[k] = v
        return v

    total_chars = _pref_len(n)
    out: list[tuple[int, int]] = []
    for cs, ce, stxt in char_spans:
        if cs >= total_chars or ce <= 0 or ce <= cs:
            continue
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if _pref_len(mid) > cs:
                hi = mid
            else:
                lo = mid + 1
        ts = lo - 1

        lo2, hi2 = min(n, ts + 1), n
        while lo2 < hi2:
            mid = (lo2 + hi2) // 2
            if _pref_len(mid) >= ce:
                hi2 = mid
            else:
                lo2 = mid + 1
        te = lo2

        # Expand across split multi-byte UTF-8 BPE boundaries
        steps = 0
        while te < n and steps < 4 and (
            tokenizer.decode(token_ids[:te], skip_special_tokens=False).endswith("\ufffd")
            or (stxt and stxt not in tokenizer.decode(token_ids[ts:te], skip_special_tokens=False))
        ):
            te += 1
            steps += 1
        while ts > 0 and tokenizer.decode(token_ids[ts:te], skip_special_tokens=False).startswith("\ufffd"):
            ts -= 1

        if te > ts:
            out.append((ts, te))
    return out


def apply_first_token_policy(
    exact_spans: list[tuple[int, int]],
    *,
    answer_start_abs: int,
    skip_first_token: bool = True,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[int]]:
    """Skip answer token #0 ONLY on a sentence starting at `answer_start_abs` (pre-filter)."""
    meas_out: list[tuple[int, int]] = []
    exact_out: list[tuple[int, int]] = []
    kept_idx: list[int] = []
    for idx, (es, ee) in enumerate(exact_spans):
        ms = es + 1 if (skip_first_token and es == answer_start_abs and (ee - es) >= 2) else es
        if 0 <= ms < ee:
            meas_out.append((ms, ee))
            exact_out.append((es, ee))
            kept_idx.append(idx)
    return meas_out, exact_out, kept_idx


def _first_non_ws_token_offset(tokenizer: Any, token_ids: list[int], decoded: str, char_pos: int) -> int:
    if 0 <= char_pos < len(decoded):
        span = map_char_spans_to_token_spans(
            tokenizer, token_ids, [(char_pos, char_pos + 1, decoded[char_pos])], decoded_text=decoded
        )
        if span:
            return span[0][0]
    return 0


def _find_subsequence(haystack: list[int], needle: list[int], start: int = 0) -> int:
    if not needle or len(needle) > len(haystack) - start:
        return -1
    first = needle[0]
    for i in range(start, len(haystack) - len(needle) + 1):
        if haystack[i] == first and haystack[i : i + len(needle)] == needle:
            return i
    return -1


def align_messages_with_exact_spans(
    messages: list[dict[str, Any]],
    target_indices: set[int],
    input_ids: list[int],
    tokenizer: Any,
    *,
    skip_first_token: bool = True,
) -> list[tuple[tuple[int, int], tuple[int, int], dict[str, Any], dict[str, Any]]]:
    """Align target sentences in `messages` onto `(meas_span, exact_span, message, sent)`."""
    aligned: list[tuple[tuple[int, int], tuple[int, int], dict[str, Any], dict[str, Any]]] = []
    n_total = len(input_ids)
    cursor = 0

    for msg_idx, m in enumerate(messages):
        if msg_idx not in target_indices:
            continue
        sents = m.get("sentences")
        if not sents:
            continue

        content = m["content"]
        turn_lo = (
            max(cursor, min(len(render_chat_tokens(tokenizer, messages[:msg_idx])), n_total))
            if msg_idx > 0
            else 0
        )
        turn_hi = (
            min(n_total, max(turn_lo, len(render_chat_tokens(tokenizer, messages[: msg_idx + 1]))))
            if msg_idx + 1 < len(messages)
            else n_total
        )

        # Search from the end so a copy in the reasoning cannot steal the visible reply.
        ans_slice_ids = input_ids[turn_lo:turn_hi]
        ans_base = turn_lo
        decoded_ans = tokenizer.decode(ans_slice_ids, skip_special_tokens=False)
        content_offset = decoded_ans.rfind(content)
        if content_offset < 0:
            # Templates may trim whitespace around content.
            pos = decoded_ans.rfind(content.strip())
            if pos < 0:
                # A template can escape a trailing marker outside the measured sentences.
                pos = decoded_ans.rfind(content[: sents[-1]["char_end"]].strip())
            if pos >= 0:
                content_offset = pos - (len(content) - len(content.lstrip()))

        if content_offset >= 0:
            first_non_ws = content_offset + (len(content) - len(content.lstrip()))
            ans_tok0 = ans_base + _first_non_ws_token_offset(tokenizer, ans_slice_ids, decoded_ans, first_non_ws)
            shifted = [(content_offset + s["char_start"], content_offset + s["char_end"], s["text"]) for s in sents]
            rel_toks = map_char_spans_to_token_spans(tokenizer, ans_slice_ids, shifted, decoded_text=decoded_ans)
            raw_exact = [(ans_base + ts, min(n_total, ans_base + te)) for ts, te in rel_toks]
            meas_spans, exact_spans, kept_idx = apply_first_token_policy(
                raw_exact, answer_start_abs=ans_tok0, skip_first_token=skip_first_token
            )
            for ms, es, ki in zip(meas_spans, exact_spans, kept_idx):
                aligned.append((ms, es, m, sents[ki]))
        else:
            c_ids = list(tokenizer.encode(content, add_special_tokens=False))
            hit = _find_subsequence(input_ids[:turn_hi], c_ids, start=max(0, ans_base - 8))
            if hit >= 0:
                turn_ids = input_ids[hit : hit + len(c_ids)]
                rel_toks = map_char_spans_to_token_spans(
                    tokenizer, turn_ids, [(s["char_start"], s["char_end"], s["text"]) for s in sents]
                )
                raw_exact = [(hit + ts, min(n_total, hit + te)) for ts, te in rel_toks]
                meas_spans, exact_spans, kept_idx = apply_first_token_policy(
                    raw_exact, answer_start_abs=hit, skip_first_token=skip_first_token
                )
                for ms, es, ki in zip(meas_spans, exact_spans, kept_idx):
                    aligned.append((ms, es, m, sents[ki]))

        cursor = turn_hi

    return aligned


def resolve_record_spans(
    rec: Mapping[str, Any],
    tokenizer: Any,
    *,
    min_words: int = 3,
    skip_first_token: bool = True,
) -> ResolvedRecord:
    """Resolve one chat through `normalize_record` into aligned token spans."""
    job = normalize_record(rec, min_words=min_words)
    if job is None:
        return ResolvedRecord([], [], [], [], excluded_short=True)

    msgs = job["messages"]
    target_idx = {i for i, m in enumerate(msgs) if m.get("sentences")}
    ids = render_chat_tokens(tokenizer, msgs, add_generation_prompt=False)
    aligned = align_messages_with_exact_spans(
        msgs, target_idx, ids, tokenizer, skip_first_token=skip_first_token
    )
    return ResolvedRecord(
        input_ids=ids,
        meas_spans=[ms for ms, _, _, _ in aligned],
        exact_spans=[es for _, es, _, _ in aligned],
        sentences=[sd for _, _, _, sd in aligned],
        excluded_short=(len(aligned) == 0),
    )
