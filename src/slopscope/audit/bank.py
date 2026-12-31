"""Package selected discovery-calibrated latents, with optional probe statistics."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from slopscope.manifest import RunLayout, atomic_write_json, sae_ckpt_path
from slopscope.sae.calibration import CALIBRATION_SCHEMA, load_calibration, require_calibration
from slopscope.sae.encoder import (
    AuditedSAEBank,
    LayerBankEntry,
    TopKSAEEncoder,
    compute_band_scales,
    compute_collinearity_weights,
)

from .calibration import load_approval_allowlist


def build_audited_bank(
    *,
    audit_path: Path | None,
    layout: RunLayout,
    out_path: Path,
    approved_json: Path,
    out_manifest: Path | None = None,
    min_words: int = 3,
    min_hi_hits: int = 4,
    allow_weak_evidence: bool = False,
    n_bands: int = 3,
    model_id: str = "",
    skip_first_token: bool = True,
) -> tuple[AuditedSAEBank, dict[str, Any]]:
    """Keep discovery calibration fixed, including when no judge or probe was used."""
    if out_manifest is not None and out_manifest.resolve() == out_path.resolve():
        raise ValueError("The bank and its JSON manifest need separate output paths.")
    sae_mode_dir = layout.resolve_sae_mode_dir()

    audit: dict[str, Any] = {}
    audit_by_ll: dict[tuple[int, int], dict[str, Any]] = {}

    if audit_path is not None and audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        aud_sum = audit.get("summary") or {}
        if aud_sum.get("calibration_schema") != CALIBRATION_SCHEMA:
            raise ValueError("This audit predates discovery calibration. Rerun slopscope audit before building.")
        if aud_sum.get("mode") and str(aud_sum["mode"]) != "mean":
            raise ValueError(f"Audit file {audit_path} was run with mode={aud_sum['mode']!r}, expected 'mean'.")
        if aud_sum.get("sae_mode_dir_name") and str(aud_sum["sae_mode_dir_name"]) != sae_mode_dir.name:
            raise ValueError(
                f"SAE directory {sae_mode_dir.name!r} does not match audited {aud_sum['sae_mode_dir_name']!r}."
            )
        for it in audit.get("latents", []):
            ll = (int(it["layer"]), int(it["latent_id"]))
            audit_by_ll[ll] = it

    selected = []
    for layer, lid in sorted(load_approval_allowlist(approved_json)):
        base = audit_by_ll.get((layer, lid), {})
        if not allow_weak_evidence and base and base["n_z10"] < min_hi_hits:
            raise ValueError(
                f"Approved latent L{layer} #{lid} had insufficient probe evidence "
                f"({base['n_z10']} strong hits). Review this selection or pass --allow-weak-evidence."
            )
        selected.append({
            "name": f"L{layer}_{lid}",
            "bank_group": "approved",
            **base,
            "layer": layer,
            "latent_id": lid,
        })

    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for it in selected:
        by_layer[int(it["layer"])].append(it)

    require_calibration(sae_mode_dir, by_layer)

    raw_entries: dict[int, LayerBankEntry] = {}
    layer_col_weights: dict[int, torch.Tensor] = {}
    manifest_entries: list[dict[str, Any]] = []

    for L, items_L in by_layer.items():
        cal = load_calibration(sae_mode_dir, L)
        ckpt = torch.load(sae_ckpt_path(sae_mode_dir, L), map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"]
        W_dec = sd["W_dec"].float()
        d_in = int(sd["b_pre"].shape[0])
        n_lat = int(sd["b_enc"].shape[0])
        if W_dec.shape == (d_in, n_lat) and d_in != n_lat:
            W_dec = W_dec.T

        encoder = TopKSAEEncoder.from_checkpoint(ckpt)

        tids: list[int] = []
        scales: list[float] = []
        names: list[str] = []

        for it in items_L:
            lid = int(it["latent_id"])
            if not 0 <= lid < n_lat:
                raise ValueError(f"Latent ID {lid} out of bounds [0, {n_lat}) for layer {L}")
            sc_val = cal["scale"][lid]
            tids.append(lid)
            scales.append(sc_val)
            names.append(str(it["name"]))
            sc_dict = it.get("scores") or {}
            manifest_entries.append(
                {
                    "layer": L,
                    "latent_id": lid,
                    "name": str(it["name"]),
                    "bank_group": str(it["bank_group"]),
                    "med_act": cal["med_act"][lid],
                    "tau_act": 0.0,
                    "scale_act": sc_val,
                    "hi_coh": sc_dict.get("high_z_coherent"),
                    "mid_coh": sc_dict.get("mid_z_coherent"),
                    "n_probe_fire": it.get("n_z0"),
                    "n_probe_z10": it.get("n_z10"),
                }
            )

        w_col = compute_collinearity_weights(W_dec[tids])
        layer_col_weights[L] = w_col
        raw_entries[L] = LayerBankEntry(
            layer=L,
            encoder=encoder,
            target_ids=torch.tensor(tids, dtype=torch.long),
            tau_act=torch.zeros(len(tids)),
            scale_act=torch.tensor(scales, dtype=torch.float32),
            w_dir=w_col.clone(),
            names=names,
        )

    band_map, band_scales = compute_band_scales(layer_col_weights, n_bands=n_bands)
    band_dir_counts = [0] * n_bands
    for L, entry in raw_entries.items():
        b = band_map[L]
        band_dir_counts[b] += entry.n_dirs
        entry.w_dir.mul_(float(band_scales[b]))

    meta_out: dict[str, Any] = {
        "pooling_mode": "mean",
        "calibration_schema": CALIBRATION_SCHEMA,
        "mu_source": "discovery_mean",
        "scale_source": "discovery",
        "min_words": int(min_words),
        "skip_first_token": bool(skip_first_token),
        "selection_source": "approved_json",
        "by_group": dict(Counter(str(x["bank_group"]) for x in selected)),
        "band_dir_counts": band_dir_counts,
        "band_scales": [round(x, 4) for x in band_scales],
        "model_id": model_id,
        "unaudited_latents": sum("n_z10" not in item for item in selected),
    }

    bank = AuditedSAEBank(entries=raw_entries, meta=meta_out)
    saved_meta = bank.save(out_path)

    manifest_path = out_manifest or out_path.with_name(out_path.stem + "_manifest.json")
    manifest_doc = {"meta": saved_meta, "entries": manifest_entries}
    atomic_write_json(manifest_path, manifest_doc, indent=2)
    return bank, manifest_doc
