"""Scoring aggregator for batch `score` and HTTP `--serve`."""

from __future__ import annotations

from typing import Any

import torch

from slopscope.sae.encoder import AuditedSAEBank, huber_excess_loss


def hit_metrics(hits: int, strong_sentences: int, n_sents: int) -> dict[str, int | float]:
    """Count every firing for the mean, but each strong sentence only once."""
    return {
        "mean_hits_per_sentence": round(hits / n_sents, 4) if n_sents else 0.0,
        "sentences_with_strong_hit": strong_sentences,
        "strong_hit_sentence_fraction": round(strong_sentences / n_sents, 4) if n_sents else 0.0,
    }


def empty_score_metrics(*, excluded_short: bool = False) -> dict[str, Any]:
    return {
        "n_sents": 0,
        "excluded_short": bool(excluded_short),
        "hits": 0,
        "hits_z1": 0,
        "unique_hits": 0,
        "z_max": 0.0,
        "huber_sum": 0.0,
        "huber_per_sent": 0.0,
        "weighted_huber_sum": 0.0,
        "weighted_huber_per_sent": 0.0,
        "severity": 0.0,
        "weighted_severity": 0.0,
        **hit_metrics(0, 0, 0),
        "sent_z_max": [],
        "sent_huber_sum": [],
        "sent_weighted_huber_sum": [],
        "top_hits": [],
        "hit_details": [],
    }


def aggregate_layer_excess(
    bank: AuditedSAEBank,
    z_by_layer: dict[int, torch.Tensor],
    *,
    n_sents: int,
    z_cap: float = 3.0,
    keep_masks: dict[int, torch.Tensor] | None = None,
    excluded_short: bool = False,
) -> dict[str, Any]:
    """Aggregate per-layer standardized excess tensors `[n_sents, D_L]` into summary & sentence metrics."""
    if n_sents <= 0:
        return empty_score_metrics(excluded_short=excluded_short)

    hits = 0
    hits_z1 = 0
    hub_sum = 0.0
    whub_sum = 0.0
    sev_sum = 0.0
    wsev_sum = 0.0
    zm = 0.0

    sent_z_max = [0.0] * n_sents
    sent_huber = [0.0] * n_sents
    sent_whuber = [0.0] * n_sents

    counts_by_name: dict[str, int] = {}
    max_by_name: dict[str, float] = {}
    top_hits: list[tuple[float, str, int]] = []

    cap = float(z_cap)
    for L in bank.layers:
        z = z_by_layer[L].float()
        entry = bank[L]
        w_dir = entry.w_dir.detach().cpu().float()
        names = entry.names

        if keep_masks is not None and L in keep_masks:
            mask = keep_masks[L]
            z = z[:, mask]
            w_dir = w_dir[mask]
            names = [nm for nm, keep in zip(names, mask.tolist()) if keep]

        if z.numel() == 0:
            continue
        nz = z > 0.0
        if not nz.any():
            continue

        huber = huber_excess_loss(z, delta=cap)
        whuber = huber * w_dir
        clamped = z.clamp_max(cap)

        hits += int(nz.sum().item())
        hits_z1 += int((z >= 1.0).sum().item())
        hub_sum += float(huber.sum().item())
        whub_sum += float(whuber.sum().item())
        sev_sum += float(clamped.sum().item())
        wsev_sum += float((clamped * w_dir).sum().item())
        zm = max(zm, float(z.max().item()))

        s_zmax = z.max(dim=1).values.tolist()
        s_hub = huber.sum(dim=1).tolist()
        s_whub = whuber.sum(dim=1).tolist()
        for si in range(n_sents):
            if s_zmax[si] > sent_z_max[si]:
                sent_z_max[si] = float(s_zmax[si])
            sent_huber[si] += float(s_hub[si])
            sent_whuber[si] += float(s_whub[si])

        for nm, hc, cm in zip(names, nz.sum(dim=0).tolist(), z.amax(dim=0).tolist()):
            if hc > 0:
                counts_by_name[nm] = counts_by_name.get(nm, 0) + int(hc)
                max_by_name[nm] = max(max_by_name.get(nm, 0.0), float(cm))

        for si_t, di_t in torch.nonzero(nz, as_tuple=False).tolist():
            top_hits.append((float(z[si_t, di_t].item()), f"L{L}:{names[di_t]}", int(si_t)))

    top_hits.sort(key=lambda x: -x[0])
    hit_details = sorted(
        [{"name": nm, "count": c, "max_z": round(max_by_name[nm], 3)} for nm, c in counts_by_name.items()],
        key=lambda x: (-x["count"], -x["max_z"]),
    )

    return {
        "n_sents": n_sents,
        "excluded_short": False,
        "hits": hits,
        "hits_z1": hits_z1,
        "unique_hits": len(hit_details),
        "z_max": round(zm, 4),
        "huber_sum": round(hub_sum, 4),
        "huber_per_sent": round(hub_sum / n_sents, 4),
        "weighted_huber_sum": round(whub_sum, 4),
        "weighted_huber_per_sent": round(whub_sum / n_sents, 4),
        "severity": round(sev_sum, 4),
        "weighted_severity": round(wsev_sum, 4),
        **hit_metrics(hits, sum(z >= 1.0 for z in sent_z_max), n_sents),
        "sent_z_max": [round(x, 4) for x in sent_z_max],
        "sent_huber_sum": [round(x, 4) for x in sent_huber],
        "sent_weighted_huber_sum": [round(x, 4) for x in sent_whuber],
        "top_hits": [[nm, round(zv, 3), si] for zv, nm, si in top_hits[:8]],
        "hit_details": hit_details,
    }
