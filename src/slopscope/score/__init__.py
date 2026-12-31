"""Audited Top-K SAE batch scoring and resident HTTP scorer."""

from .engine import aggregate_layer_excess, empty_score_metrics
from .scorer import FrozenBankScorer, score_jsonl_with_bank
from .server import make_scorer_http_server, serve_frozen_scorer

__all__ = [
    "FrozenBankScorer",
    "aggregate_layer_excess",
    "empty_score_metrics",
    "make_scorer_http_server",
    "score_jsonl_with_bank",
    "serve_frozen_scorer",
]
