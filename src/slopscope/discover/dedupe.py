"""Cross-layer SAE family deduplication."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slopscope.manifest import list_sae_layers, require_sae_mode_dir, sae_ckpt_path, sae_features_path


def _text_hash(txt: str) -> str:
    norm = " ".join(txt.strip().lower().split())
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()


def _is_boundary_artifact(feat: dict[str, Any], boundary_tokens: tuple[str, ...] = ()) -> bool:
    exs = feat.get("examples") or []
    if not exs or not boundary_tokens:
        return False
    hits = sum(any(tok in str(e.get("text", "")) for tok in boundary_tokens) for e in exs)
    return hits >= max(3, len(exs) // 3)


def load_mode_features(
    mode_dir: Path,
    *,
    boundary_tokens: Iterable[str] | None = None,
) -> tuple[dict[int, dict[int, dict[str, Any]]], dict[int, torch.Tensor]]:
    """Load `features_by_layer[L][fid]` and unit-norm `W_dec[L]` (`[M, D]` float32)."""
    btoks = tuple(str(t) for t in (boundary_tokens or ()) if t)
    feats_by_layer: dict[int, dict[int, dict[str, Any]]] = {}
    wdec_by_layer: dict[int, torch.Tensor] = {}

    for L in list_sae_layers(mode_dir, require_ckpt=True):
        flist = json.loads(sae_features_path(mode_dir, L).read_text(encoding="utf-8"))
        fmap: dict[int, dict[str, Any]] = {}
        for f in flist:
            fid = int(f["latent_id"])
            f["_hashes"] = {_text_hash(str(e.get("text", ""))) for e in (f.get("examples") or [])}
            f["_boundary"] = _is_boundary_artifact(f, btoks)
            fmap[fid] = f
        feats_by_layer[L] = fmap

        ckpt = torch.load(sae_ckpt_path(mode_dir, L), map_location="cpu", weights_only=True)
        w = ckpt["state_dict"]["W_dec"].float()
        wdec_by_layer[L] = w / w.norm(dim=1, keepdim=True).clamp_min(1e-8)

    return feats_by_layer, wdec_by_layer


def match_layer_pair(
    fa: dict[int, dict[str, Any]],
    fb: dict[int, dict[str, Any]],
    wa: torch.Tensor,
    wb: torch.Tensor,
    *,
    is_skip: bool = False,
) -> list[tuple[int, int, float, int, float]]:
    """Return mutual-best matches `(fid_a, fid_b, score, shared_ex, dec_cos)` between two layers."""
    ids_a = sorted(fa.keys())
    ids_b = sorted(fb.keys())
    if not ids_a or not ids_b:
        return []

    cos_mat = (wa[ids_a] @ wb[ids_b].T).numpy()
    b_by_hash: dict[str, list[int]] = defaultdict(list)
    for bi, fid_b in enumerate(ids_b):
        for h in fb[fid_b]["_hashes"]:
            b_by_hash[h].append(bi)

    cos_only_thresh = 0.78 if is_skip else 0.70
    cos_with2_thresh = 0.55 if is_skip else 0.45

    best_for_a: dict[int, tuple[float, int, int, float]] = {}
    best_for_b: dict[int, tuple[float, int, int, float]] = {}
    row_argmax = np.argmax(cos_mat, axis=1)
    row_max = cos_mat[np.arange(len(ids_a)), row_argmax]

    for ai, fid_a in enumerate(ids_a):
        ov_counts: Counter[int] = Counter()
        for h in fa[fid_a]["_hashes"]:
            for bi in b_by_hash.get(h, ()):
                ov_counts[bi] += 1
        cands = set(ov_counts.keys())
        if float(row_max[ai]) >= cos_only_thresh and ov_counts.get(int(row_argmax[ai]), 0) >= 1:
            cands.add(int(row_argmax[ai]))

        for bi in cands:
            shared = ov_counts.get(bi, 0)
            c = float(cos_mat[ai, bi])
            if not (
                shared >= 3
                or (shared >= 2 and c >= cos_with2_thresh)
                or (shared >= 1 and c >= cos_only_thresh)
            ):
                continue
            score = shared * 0.25 + max(0.0, c)
            if ai not in best_for_a or score > best_for_a[ai][0]:
                best_for_a[ai] = (score, bi, shared, c)
            if bi not in best_for_b or score > best_for_b[bi][0]:
                best_for_b[bi] = (score, ai, shared, c)

    return [
        (ids_a[ai], ids_b[bi], sc, shared, c)
        for ai, (sc, bi, shared, c) in best_for_a.items()
        if best_for_b.get(bi, (0.0, -1, 0, 0.0))[1] == ai
    ]


def build_families(
    feats_by_layer: dict[int, dict[int, dict[str, Any]]],
    wdec_by_layer: dict[int, torch.Tensor],
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], str]]:
    """Build cross-layer vertical chains via mutual-best matching (`L -> L+1` + skip `L -> L+2`)."""
    layers = sorted(feats_by_layer.keys())
    next_link: dict[tuple[int, int], tuple[int, int]] = {}
    prev_link: dict[tuple[int, int], tuple[int, int]] = {}

    for i in range(len(layers) - 1):
        La, Lb = layers[i], layers[i + 1]
        for fa, fb, *_ in match_layer_pair(
            feats_by_layer[La], feats_by_layer[Lb], wdec_by_layer[La], wdec_by_layer[Lb], is_skip=False
        ):
            next_link[(La, fa)] = (Lb, fb)
            prev_link[(Lb, fb)] = (La, fa)

    for i in range(len(layers) - 2):
        La, Lb = layers[i], layers[i + 2]
        unmatched_a = {fid: f for fid, f in feats_by_layer[La].items() if (La, fid) not in next_link}
        unmatched_b = {fid: f for fid, f in feats_by_layer[Lb].items() if (Lb, fid) not in prev_link}
        for fa, fb, *_ in match_layer_pair(
            unmatched_a, unmatched_b, wdec_by_layer[La], wdec_by_layer[Lb], is_skip=True
        ):
            next_link[(La, fa)] = (Lb, fb)
            prev_link[(Lb, fb)] = (La, fa)

    families: list[dict[str, Any]] = []
    node_to_fam: dict[tuple[int, int], str] = {}
    fam_idx = 0

    for L in layers:
        for fid in sorted(feats_by_layer[L].keys()):
            root = (L, fid)
            if root in prev_link:
                continue
            chain: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = root
            while cur is not None:
                chain.append(cur)
                cur = next_link.get(cur)

            fam_id = f"mf_{fam_idx:05d}"
            fam_idx += 1
            for node in chain:
                node_to_fam[node] = fam_id

            members: list[dict[str, Any]] = []
            boundary_votes = 0
            best_member: tuple[int, int, dict[str, Any]] | None = None
            best_sharp = -1.0

            for mL, mfid in chain:
                mf = feats_by_layer[mL][mfid]
                if mf.get("_boundary"):
                    boundary_votes += 1
                ng = int(mf.get("n_groups", 0))
                ent = float(mf.get("group_entropy", 0.0))
                enr = float(mf.get("enrich_target_vs_ref", 1.0))
                sharp = float(mf.get("top25_act", 0.0)) * ent * math.log1p(ng)
                if sharp > best_sharp:
                    best_sharp = sharp
                    best_member = (mL, mfid, mf)
                members.append(
                    {
                        "layer": mL,
                        "latent_id": mfid,
                        "fire_count": int(mf.get("fire_count", 0)),
                        "n_groups": ng,
                        "group_entropy": ent,
                        "top25_act": float(mf.get("top25_act", 0.0)),
                        "act10": float(mf.get("act10", 0.0)),
                        "enrich_target_vs_ref": enr,
                        "dlg_share": float(mf.get("dlg_share", 0.0)),
                        "rel_pos_mean": float(mf.get("rel_pos_mean", 0.5)),
                        "turn_delta": float(mf.get("turn_delta", 0.0)),
                    }
                )

            assert best_member is not None
            bL, bfid, bf = best_member
            peak_enr = max(members, key=lambda x: x["enrich_target_vs_ref"])

            families.append(
                {
                    "family_id": fam_id,
                    "mode": "mean",
                    "chain_len": len({m["layer"] for m in members}),
                    "layer_min": chain[0][0],
                    "layer_max": chain[-1][0],
                    "peak_layer": bL,
                    "peak_latent_id": bfid,
                    "is_boundary_artifact": boundary_votes >= max(1, (len(chain) + 1) // 2),
                    "fire_count": int(bf.get("fire_count", 0)),
                    "fire_rate": float(bf.get("fire_rate", 0.0)),
                    "n_groups": int(bf.get("n_groups", 0)),
                    "group_entropy": float(bf.get("group_entropy", 0.0)),
                    "top25_act": float(bf.get("top25_act", 0.0)),
                    "act10": float(bf.get("act10", 0.0)),
                    "universal_score": round(best_sharp, 4),
                    "enrich_target_vs_ref": float(bf.get("enrich_target_vs_ref", 1.0)),
                    "peak_enrich": peak_enr["enrich_target_vs_ref"],
                    "peak_enrich_layer": peak_enr["layer"],
                    "dlg_share": float(bf.get("dlg_share", 0.0)),
                    "rel_pos_mean": float(bf.get("rel_pos_mean", 0.5)),
                    "turn_mean": float(bf.get("turn_mean", 0.0)),
                    "turn_delta": float(bf.get("turn_delta", 0.0)),
                    "examples": bf.get("examples") or [],
                    "members": members,
                    "_other_hashes": [
                        feats_by_layer[layer][latent]["_hashes"]
                        for layer, latent in chain
                        if (layer, latent) != (bL, bfid)
                    ],
                }
            )

    return families, node_to_fam


def _supported(matched: set[int], size: int) -> bool:
    """Require corroboration from at least two members covering at least half the chain."""
    return len(matched) >= 2 and 2 * len(matched) >= size


def merge_split_families(families: list[dict[str, Any]], *, min_shared: int = 3) -> list[dict[str, Any]]:
    """Merge chains on a direct peak match or repeated evidence across both chains."""
    def _act10(f: dict[str, Any]) -> float:
        exs = f.get("examples") or []
        return float(exs[9]["act"]) if len(exs) >= 10 else float(f.get("act10", 0.0))

    order = sorted(
        range(len(families)),
        key=lambda i: (int(families[i]["is_boundary_artifact"]), -_act10(families[i]), -families[i]["universal_score"]),
    )
    # Member zero is the peak. Keep each member's examples separate so scattered
    # single-sentence overlaps cannot add up to a match.
    chains = [
        [{_text_hash(str(e.get("text", ""))) for e in f.get("examples") or ()}, *f.get("_other_hashes", ())]
        for f in families
    ]
    by_hash: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, chain in enumerate(chains):
        for member, hashes in enumerate(chain):
            for h in hashes:
                by_hash[h].append((i, member))

    absorbed: set[int] = set()
    merged: list[dict[str, Any]] = []
    for i in order:
        if i in absorbed:
            continue
        fi = families[i]
        # Only the original chain can admit matches. Absorbed chains never extend it.
        support: dict[int, tuple[set[int], set[int]]] = defaultdict(lambda: (set(), set()))
        mates: set[int] = set()
        for a, hashes in enumerate(chains[i]):
            overlaps: Counter[tuple[int, int]] = Counter()
            for h in hashes:
                overlaps.update(by_hash[h])
            for (j, b), shared in overlaps.items():
                if shared < min_shared or i == j or j in absorbed or j in mates:
                    continue
                if families[j]["is_boundary_artifact"] != fi["is_boundary_artifact"]:
                    continue
                left, right = support[j]
                left.add(a)
                right.add(b)
                if (a == b == 0) or (_supported(left, len(chains[i])) and _supported(right, len(chains[j]))):
                    mates.add(j)
        if not mates:
            merged.append(fi)
            continue

        group = [fi] + [families[j] for j in mates]
        absorbed.update(mates)

        seen_ml: set[tuple[int, int]] = set()
        all_members: list[dict[str, Any]] = []
        for g in group:
            for m in g["members"]:
                key = (int(m["layer"]), int(m["latent_id"]))
                if key not in seen_ml:
                    seen_ml.add(key)
                    all_members.append(m)
        all_members.sort(key=lambda m: (m["layer"], m["latent_id"]))
        distinct_layers = sorted({m["layer"] for m in all_members})
        peak_enr = max(all_members, key=lambda x: x["enrich_target_vs_ref"])

        out = {
            **fi,
            "chain_len": len(distinct_layers),
            "layer_min": distinct_layers[0],
            "layer_max": distinct_layers[-1],
            "members": all_members,
            "merged_subchains": len(group),
            "peak_enrich": peak_enr["enrich_target_vs_ref"],
            "peak_enrich_layer": peak_enr["layer"],
        }
        merged.append(out)

    for k, f in enumerate(merged):
        f["family_id"] = f"mf_{k:05d}"
    return merged


def dedupe_sae_directory(
    sae_root: Path,
    out_dir: Path | None = None,
    *,
    min_shared_merge: int = 3,
    min_groups: int = 5,
    boundary_tokens: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Run cross-layer deduplication on an SAE directory."""
    t0 = time.time()
    out = out_dir or (sae_root / "dedup")
    out.mkdir(parents=True, exist_ok=True)

    mode_dir = require_sae_mode_dir(sae_root)
    stats: dict[str, Any] = {}
    tm = time.time()
    feats, wdecs = load_mode_features(mode_dir, boundary_tokens=boundary_tokens)
    if not feats:
        raise ValueError(f"No SAE features in {mode_dir}")
    raw_nodes = sum(len(v) for v in feats.values())
    fams_raw, _ = build_families(feats, wdecs)
    fams = merge_split_families(fams_raw, min_shared=min_shared_merge)

    len_hist = Counter(f["chain_len"] for f in fams)
    stats["mean"] = {
        "raw_latents": raw_nodes,
        "pre_merge_chains": len(fams_raw),
        "total_families": len(fams),
        "multi_layer_families_len2plus": sum(1 for f in fams if f["chain_len"] >= 2),
        "boundary_artifact_families": sum(1 for f in fams if f["is_boundary_artifact"]),
        "max_chain_len": max(len_hist) if len_hist else 0,
        "elapsed_s": round(time.time() - tm, 2),
    }

    for f in fams:
        f.pop("_other_hashes", None)
    fams.sort(key=lambda f: (-int(not f["is_boundary_artifact"]), -f["universal_score"]))
    (out / "families_mean_all.json").write_text(json.dumps(fams), encoding="utf-8")
    compact = [f for f in fams if f["chain_len"] >= min(2, len(feats)) and f["n_groups"] >= min_groups]
    if not compact:
        compact = fams
    (out / "families_mean.json").write_text(json.dumps(compact), encoding="utf-8")
    stats["mean"]["compact_exported"] = len(compact)

    stats["total_elapsed_s"] = round(time.time() - t0, 2)
    (out / "dedupe_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats
