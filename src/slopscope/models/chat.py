"""Translate SlopScope messages to the checkpoint's chat template."""

from collections.abc import Mapping
from typing import Any

import torch


def special_tokens(tokenizer: Any) -> list[str]:
    """Only use control tokens declared by the loaded tokenizer."""
    tokens = set(getattr(tokenizer, "all_special_tokens", ()) or ())
    tokens.update(str(t) for t in getattr(tokenizer, "added_tokens_decoder", {}).values() if t.special)
    return sorted(t for t in tokens if t)


def _extract_token_ids(raw: Any) -> list[int]:
    if isinstance(raw, Mapping):
        if "input_ids" not in raw:
            raise TypeError(f"Expected 'input_ids' in mapping from tokenizer, got keys {list(raw.keys())}")
        raw = raw["input_ids"]
    if isinstance(raw, torch.Tensor):
        raw = raw[0].tolist() if raw.ndim == 2 else raw.tolist()
    elif isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]
    return [int(x) for x in raw]


def _apply_template_strict(
    tokenizer: Any,
    clean_msgs: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
) -> list[int]:
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    if enable_thinking is not None and "enable_thinking" in tokenizer.chat_template:
        kwargs["enable_thinking"] = bool(enable_thinking)

    try:
        raw = tokenizer.apply_chat_template(clean_msgs, **kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"tokenizer.apply_chat_template failed for {type(tokenizer).__name__}: {exc}"
        ) from exc
    return _extract_token_ids(raw)


def render_chat_tokens(
    tokenizer: Any, messages: list[dict[str, Any]], *, add_generation_prompt: bool = False
) -> list[int]:
    """Render only chat fields. The template decides how to represent reasoning."""
    clean_msgs = []
    for m in messages:
        item = {"role": m["role"], "content": m["content"]}
        if m.get("reasoning"):
            # HF templates use either spelling. JSONL has just one.
            item["reasoning"] = item["reasoning_content"] = m["reasoning"]
        clean_msgs.append(item)

    if not getattr(tokenizer, "chat_template", None):
        if len(clean_msgs) == 1 and clean_msgs[0]["role"] == "assistant":
            return _extract_token_ids(tokenizer.encode(clean_msgs[0]["content"], add_special_tokens=True))
        joined = "\n\n".join(f"{m['role']}: {m['content']}" for m in clean_msgs)
        return _extract_token_ids(tokenizer.encode(joined, add_special_tokens=True))

    if (
        not add_generation_prompt
        and len(clean_msgs) >= 2
        and clean_msgs[-1]["role"] == "assistant"
        and "enable_thinking" in tokenizer.chat_template
        and not clean_msgs[-1].get("reasoning")
    ):
        # Include the non-thinking generation cue (e.g. Gemma 4’s empty thought channel).
        prompt_ids = _apply_template_strict(
            tokenizer,
            clean_msgs[:-1],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        comp_ids = _extract_token_ids(
            tokenizer.encode(str(clean_msgs[-1]["content"]), add_special_tokens=False)
        )
        return prompt_ids + comp_ids

    return _apply_template_strict(
        tokenizer,
        clean_msgs,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=any(m.get("reasoning") for m in clean_msgs),
    )
