"""Compact whole-word evidence for a sentence feature, using the live token states."""

from __future__ import annotations

import re
from functools import cached_property
from itertools import accumulate
from math import sqrt

import torch
from torch.nn import functional as F

from slopscope.capture.spans import map_char_spans_to_token_spans
from slopscope.sae.encoder import TopKSAEEncoder

WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")


def token_drops(encoder: TopKSAEEncoder, states: torch.Tensor, latents: list[int]) -> torch.Tensor:
    """Drop in preactivation when leaving each token state out of the sentence mean."""
    n = len(states)
    if n < 2:
        raise ValueError("Attribution needs at least two measured tokens")
    h = states.to(device=encoder.mu.device, dtype=torch.float32)
    total = h.sum(dim=0)
    full = F.normalize(total / n - encoder.mu, dim=0, eps=1e-8)
    rest = F.normalize((total - h) / (n - 1) - encoder.mu, dim=-1, eps=1e-8)
    # The two encoder biases cancel. Each feature's scale is constant over the sentence.
    return F.linear(full - rest, encoder.W_enc[latents])


class SentenceEvidence:
    """Reuse word boundaries across features and layers. Never retain a hidden state."""

    def __init__(self, tokenizer, ids, measured, exact, text: str):
        self.tokenizer = tokenizer
        self.ids = ids
        self.start, self.end = measured
        self.exact = exact
        self.text = text

    @cached_property
    def windows(self) -> list[tuple[int, int, int, int]]:
        first, last = self.exact
        ids = self.ids[first:last]
        decoded = self.tokenizer.decode(ids, skip_special_tokens=False)
        base = decoded.find(self.text)
        if base < 0:
            return []
        words = [(base + m.start(), base + m.end(), m.group()) for m in WORD.finditer(self.text)]
        spans = map_char_spans_to_token_spans(self.tokenizer, ids, words, decoded_text=decoded)
        if len(words) != len(spans):
            return []

        limit = min(10, (self.end - self.start) // 2)
        windows = []
        for i, (left, _) in enumerate(spans):
            if first + left < self.start:
                continue
            for j in range(i, len(spans)):
                right = spans[j][1]
                if right - left > limit or first + right > self.end:
                    break
                if j > i and not decoded[words[j - 1][1] : words[j][0]].isspace():
                    break
                lo, hi = words[i][0], words[j][1]
                # Some tokens include punctuation or part of an adjacent word.
                if (
                    self.tokenizer.decode(ids[left:right], skip_special_tokens=False).strip()
                    == decoded[lo:hi]
                ):
                    windows.append((first + left, first + right, lo - base, hi - base))
        return windows

    def best_span(self, drops: list[float]) -> dict[str, int] | None:
        prefix = list(accumulate(drops, initial=0.0))
        best = 0.0
        span = None
        for a, b, lo, hi in self.windows:
            score = (prefix[b - self.start] - prefix[a - self.start]) / sqrt(b - a)
            if score > best:
                best = score
                span = {"char_start": lo, "char_end": hi, "token_start": a, "token_end": b}
        return span

    def highlights(self, encoder: TopKSAEEncoder, h: torch.Tensor, latents: list[int]):
        if not self.windows:
            return {}
        drops = token_drops(encoder, h[self.start : self.end], latents)
        return {
            lid: span
            for lid, values in zip(latents, drops.T.tolist())
            if (span := self.best_span(values)) is not None
        }
