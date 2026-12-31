"""The named Explorer lenses used for browsing and pre-review audits."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Columns = dict[str, np.ndarray]


def universal(c: Columns) -> np.ndarray:
    return c["top25_act"] * c["group_entropy"] * np.log1p(c["n_groups"])


@dataclass(frozen=True)
class Lens:
    label: str
    gate: str
    test: Callable[[Columns], np.ndarray]
    score: Callable[[Columns], np.ndarray] = universal
    order: str = "activation × H × log(groups)"
    metric: str | None = None
    about: str = ""  # the rule in plain words, shown in Explorer

    def rows(self, cols: Columns) -> list[int]:
        """Return matching rows in lens order, breaking ties by layer then latent ID."""
        rows = np.flatnonzero(self.test(cols))
        scores = self.score(cols)
        return rows[np.argsort(-scores[rows], kind="stable")].tolist()


LENSES = {
    "all": Lens("All", "every latent", lambda c: np.ones(len(c["latent_id"]), dtype=bool),
                about="Every feature, the most widespread and strongest first."),
    "strong": Lens(
        "Strong Activations", "chain ≥ 4 layers, 15 groups, H ≥ 0.70 and act10 ≥ 0.50",
        lambda c: (c["chain_len"] >= 4) & (c["n_groups"] >= 15)
        & (c["group_entropy"] >= 0.70) & (c["act10"] >= 0.50),
        score=lambda c: c["act10"], order="act10", metric="act10",
        about="Found in 4 or more layers and 15 or more groups, spread evenly, with a strong 10th-best example.",
    ),
    "universal": Lens(
        "Universal Habits", "at least 15 groups and H ≥ 0.70",
        lambda c: (c["n_groups"] >= 15) & (c["group_entropy"] >= 0.70),
        metric="group_entropy",
        about="Found in 15 or more groups and spread evenly across them.",
    ),
    "enriched": Lens(
        "Target vs Reference", "at least 10 groups, H ≥ 0.55 and enrichment > 1×",
        lambda c: (c["n_groups"] >= 10) & (c["group_entropy"] >= 0.55) & (c["enrich_target_vs_ref"] > 1),
        score=lambda c: c["enrich_target_vs_ref"] * np.log1p(c["n_groups"]) * c["top25_act"],
        order="enrichment × log(groups) × activation", metric="enrich_target_vs_ref",
        about="More common in your text than in the reference corpus, across 10 or more groups.",
    ),
    "dialogue": Lens(
        "Dialogue Habits", "at least 10 groups and dialogue ≥ 50%",
        lambda c: (c["n_groups"] >= 10) & (c["dlg_share"] >= 0.50),
        metric="dlg_share",
        about="Mostly in quoted speech, across 10 or more groups.",
    ),
    "drift": Lens(
        "Late-Turn Drift", "at least 8 groups", lambda c: c["n_groups"] >= 8,
        score=lambda c: c["turn_delta"], order="T±Δ", metric="turn_delta",
        about="Fires more in later turns of a chat than in early ones; 8 or more groups.",
    ),
}
