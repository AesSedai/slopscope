"""Freeze the deployment encoder's activation scale on discovery rows."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from slopscope.manifest import atomic_write_json

from .encoder import TopKSAEEncoder

CALIBRATION_SCHEMA = "slopscope-cal/2"


def calibration_path(mode_dir: Path, layer: int) -> Path:
    return mode_dir / f"calibration_L{layer:02d}.json"


def require_calibration(mode_dir: Path, layers: Iterable[int]) -> None:
    """Check the requested layers before starting probe capture or packaging a bank."""
    missing = [str(layer) for layer in sorted(set(layers)) if not calibration_path(mode_dir, layer).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing discovery calibration for layers {', '.join(missing)}. "
            "Resume slopscope discover with the same model, --run and training settings, "
            "omitting --input. Incomplete layers will be retrained."
        )


@torch.no_grad()
def calibrate_layer(mode_dir: Path, layer: int, encoder: TopKSAEEncoder, rows: torch.Tensor) -> None:
    """Encode raw discovery rows in batches, keeping only the sparse Top-K winners."""
    if not len(rows):
        raise ValueError("Cannot calibrate an empty discovery corpus.")
    ids = np.empty((len(rows), encoder.k), dtype=np.int32)
    values = np.empty_like(ids, dtype=np.float32)
    for start in range(0, len(rows), 4096):
        batch = rows[start : start + 4096].to(encoder.mu.device, dtype=torch.float32)
        indices, acts = encoder.encode_sparse(batch)
        ids[start : start + len(batch)] = indices.cpu().numpy()
        values[start : start + len(batch)] = acts.cpu().numpy()

    active = values > 0
    keys = ids[active]
    counts = np.bincount(keys, minlength=encoder.n_latents)
    by_latent = values[active][np.argsort(keys, kind="stable")]
    medians = [
        float(np.median(column)) if len(column) else 0.0
        for column in np.split(by_latent, counts.cumsum()[:-1])
    ]
    atomic_write_json(
        calibration_path(mode_dir, layer),
        {
            "schema": CALIBRATION_SCHEMA,
            "n_sentences": len(rows),
            "med_act": medians,
            "scale": [max(0.05, median) for median in medians],
        },
    )


def load_calibration(mode_dir: Path, layer: int) -> dict:
    return json.loads(calibration_path(mode_dir, layer).read_text(encoding="utf-8"))
