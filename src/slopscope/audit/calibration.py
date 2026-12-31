"""Read the review decisions Explorer saves in review.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REVIEW_SCHEMA = "slopscope-review/1"
REVIEW_FIELDS = {"layer", "latent_id", "label", "note", "family_id", "metrics", "updated_at"}
# "latents" holds the kept latents that build and audit use; "dropped" records the ones reviewed and left out.
REVIEW_KEYS = {"schema", "latents", "dropped"}


def check_review(raw: Any, where: str = "review.json") -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Validate a review object and return (kept, dropped) pairs in file order, once per latent.

    An empty selection is valid here; `load_approval_allowlist` adds the rule that build needs at least one.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a review object in {where}.")  # noqa: TRY004 - callers report ValueError as a bad file
    if "summary" in raw:
        raise ValueError(f"Expected review.json, got an audit report in {where}.")
    if raw.get("schema", REVIEW_SCHEMA) != REVIEW_SCHEMA or raw.keys() - REVIEW_KEYS:
        raise ValueError(f"Expected a {REVIEW_SCHEMA} review in {where}.")
    out: dict[str, dict[tuple[int, int], None]] = {}
    for key in ("latents", "dropped"):
        entries = raw.get(key, [])
        if not isinstance(entries, list):
            raise ValueError(f"Expected a list at {key} in {where}.")  # noqa: TRY004 - same as above
        pairs: dict[tuple[int, int], None] = {}
        for i, item in enumerate(entries):
            if not isinstance(item, dict) or item.keys() - REVIEW_FIELDS:
                raise ValueError(f"Unsupported review entry at {key}[{i}] in {where}.")
            layer, lid = item.get("layer"), item.get("latent_id")
            if any(type(v) is not int or v < 0 for v in (layer, lid)):
                raise ValueError(f"Expected non-negative integer layer and latent_id at {key}[{i}] in {where}.")
            pairs[layer, lid] = None
        out[key] = pairs
    both = out["latents"].keys() & out["dropped"].keys()
    if both:
        layer, lid = min(both)
        raise ValueError(f"L{layer} latent {lid} is both kept and dropped in {where}.")
    return list(out["latents"]), list(out["dropped"])


def load_approval_allowlist(approved_path: Path) -> list[tuple[int, int]]:
    """Return the kept pairs in review order, once per latent."""
    kept, _ = check_review(json.loads(approved_path.read_text(encoding="utf-8")), str(approved_path))
    if not kept:
        raise ValueError(f"No latents kept in {approved_path}. Keep latents in `slopscope review` first.")
    return kept
