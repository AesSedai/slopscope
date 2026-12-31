"""Per-layer confound residualization, Top-K SAE training, and cohort enrichment analysis."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from slopscope.manifest import atomic_write_json
from slopscope.workers import run_gpu_workers

from .calibration import calibrate_layer, calibration_path
from .encoder import TopKSAE, TopKSAEEncoder
from .progress import TrainingProgress


def derive_sae_seed(base_seed: int, layer: int) -> int:
    """Derive an independent deterministic 31-bit seed for `(base_seed, layer)`."""
    digest = hashlib.blake2b(f"slopscope-sae:{int(base_seed)}:mean:{int(layer)}".encode(), digest_size=4)
    return int.from_bytes(digest.digest(), "little") & 0x7FFFFFFF


def _read_manifest_layers(act_dir: Path) -> list[int]:
    mp = act_dir / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing manifest.json in activation directory: {act_dir}")
    return [int(x) for x in json.loads(mp.read_text(encoding="utf-8"))["layers"]]


def load_activation_metas(
    sources: list[tuple[str, Path]],
    *,
    min_words: int = 3,
    override_source_with_name: bool = False,
    include_groups: set[str] | None = None,
    exclude_groups: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[Path, str, list[int], list[int]]]]:
    """Index `sentences_meta.jsonl` across one or more activation directories."""
    metas: list[dict[str, Any]] = []
    shard_plan: list[tuple[Path, str, list[int], list[int]]] = []

    for src_name, act_dir in sources:
        meta_path = act_dir / "sentences_meta.jsonl"
        if not meta_path.is_file():
            continue
        manifest_layers = _read_manifest_layers(act_dir)
        done_path = act_dir / "completed_jobs.jsonl"
        completed_ids: set[str] | None = None
        if done_path.is_file():
            completed_ids = set()
            with done_path.open("r", encoding="utf-8") as df:
                for line in df:
                    if line.strip():
                        try:
                            completed_ids.add(str(json.loads(line)["job_id"]))
                        except (json.JSONDecodeError, KeyError):
                            continue

        by_shard: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        seen_sent_keys: set[tuple[str, int, int]] = set()
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if int(m.get("word_count", 0)) < min_words:
                    continue
                jid = m.get("job_id")
                if completed_ids is not None and jid is not None:
                    if str(jid) not in completed_ids:
                        continue
                    skey = (str(jid), int(m.get("turn_idx", 0)), int(m.get("sent_idx", -1)))
                    if skey[2] >= 0:
                        if skey in seen_sent_keys:
                            continue
                        seen_sent_keys.add(skey)
                m["_src"] = src_name
                if override_source_with_name or not m.get("source"):
                    m["source"] = src_name
                m.setdefault("group", str(m.get("job_id") or "unknown"))
                if include_groups is not None and m["group"] not in include_groups:
                    continue
                if exclude_groups and m["group"] in exclude_groups:
                    continue
                raw_sid = m["shard_id"]
                sid_key = f"{raw_sid:05d}" if isinstance(raw_sid, int) else str(raw_sid)
                by_shard.setdefault(sid_key, []).append((int(m["row_idx"]), m))

        for sid_key in sorted(by_shard):
            sf = act_dir / "shards" / f"shard_{sid_key}.safetensors"
            if not sf.is_file():
                continue
            rows = by_shard[sid_key]
            shard_plan.append((sf, sid_key, [r for r, _ in rows], manifest_layers))
            metas.extend(m for _, m in rows)

    return metas, shard_plan


def plan_holdout(act_dir: Path, *, fraction: float, seed: int, min_words: int) -> dict[str, Any]:
    """Reserve whole target groups within a sentence budget, using only capture metadata."""
    metas, _ = load_activation_metas([("target", act_dir)], min_words=min_words)
    counts = Counter(m["group"] for m in metas)
    groups = sorted(counts)
    random.Random(seed).shuffle(groups)
    budget = min(round(len(metas) * fraction), max(0, len(metas) - 1))
    held_out = []
    n_probe = 0
    for group in groups:
        if n_probe + counts[group] <= budget:
            held_out.append(group)
            n_probe += counts[group]
        if n_probe == budget:
            break
    return {
        "seed": seed,
        "groups": sorted(held_out),
        "probe_sentences": n_probe,
        "train_sentences": len(metas) - n_probe,
    }


def load_layers_from_shards(
    shard_plan: list[tuple[Path, Any, list[int], list[int]]],
    *,
    layers: list[int],
) -> dict[int, torch.Tensor]:
    """Load requested layers in a single shard pass as CPU fp16 `[N, D]` tensors."""
    if not layers:
        return {}
    chunks: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    for sf, _sid, row_ids, manifest_layers in shard_plan:
        l_indices = [manifest_layers.index(L) for L in layers]
        lo, hi = min(l_indices), max(l_indices) + 1
        rel_idx = [li - lo for li in l_indices]
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            sub = f.get_slice("mean")[:, lo:hi, :]
            if not (len(row_ids) == sub.shape[0] and row_ids == list(range(sub.shape[0]))):
                sub = sub.index_select(0, torch.tensor(row_ids, dtype=torch.long))
            for L, ri in zip(layers, rel_idx):
                chunks[L].append(sub[:, ri, :].contiguous())
    return {L: torch.cat(chunks[L], dim=0) for L in layers}


def build_confound_matrix(metas: list[dict[str, Any]]) -> torch.Tensor:
    """Build 10-column surface/structural nuisance design matrix `[N, 10]` for Ridge regression."""
    f_mat = np.zeros((len(metas), 10), dtype=np.float32)
    for i, m in enumerate(metas):
        rp = float(m.get("rel_pos", 0.5))
        f_mat[i, 0] = 1.0
        f_mat[i, 1] = 1.0 if m.get("is_dialogue") else 0.0
        f_mat[i, 2] = 1.0 if m.get("has_quotes") else 0.0
        f_mat[i, 3] = 1.0 if m.get("has_asterisks") else 0.0
        f_mat[i, 4] = rp
        f_mat[i, 5] = rp * rp
        f_mat[i, 6] = math.log1p(float(m.get("word_count", 1)))
        f_mat[i, 7] = math.log1p(float(m.get("turn_idx", 0)))
        f_mat[i, 8] = 1.0 if int(m.get("sent_idx", 1)) == 0 else 0.0
        f_mat[i, 9] = 1.0 if int(m.get("sent_idx", 0)) == max(0, int(m.get("n_sents_in_turn", 1)) - 1) else 0.0
    return torch.from_numpy(f_mat)


@torch.no_grad()
def residualize_confounds(
    X_in: torch.Tensor,
    F_in: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    ridge: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regress out nuisance confounds and L2-normalize onto the unit hypersphere."""
    dev = torch.device(device) if device is not None else X_in.device
    X = X_in.to(device=dev, dtype=torch.float32, copy=True)
    mu_raw = X.mean(dim=0)
    Fm = F_in.to(device=dev, dtype=torch.float32)

    ftf = (Fm.T @ Fm).double() + ridge * torch.eye(Fm.shape[1], device=dev, dtype=torch.float64)
    W = torch.linalg.solve(ftf, (Fm.T @ X).double()).float()
    X.sub_(Fm @ W)
    X.div_(X.norm(dim=1, keepdim=True).clamp_min(1e-8))
    return X, mu_raw


def train_topk_sae(
    X: torch.Tensor,
    *,
    n_latents: int = 2048,
    k: int = 16,
    aux_k: int = 64,
    epochs: int = 12,
    batch_size: int = 2048,
    lr: float = 4e-4,
    aux_alpha: float = 1.0 / 32.0,
    seed: int = 42,
) -> tuple[TopKSAE, dict[str, float]]:
    """Train a Gao et al. Top-K SAE with dead-latent auxiliary loss on `[N, D]` unit vectors."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    device = X.device
    n, d = X.shape
    sae = TopKSAE(d, n_latents, k=k, aux_k=aux_k).to(device)
    with torch.no_grad():
        sae.b_pre.copy_(X.mean(dim=0))

    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.05)

    steps_since_fire = torch.zeros(n_latents, dtype=torch.long, device=device)
    dead_thresh = max(50, steps_per_epoch // 2)
    use_amp = device.type == "cuda"

    t0 = time.time()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            xb = X[perm[s : s + batch_size]]
            dead_mask = steps_since_fire >= dead_thresh
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _xhat, z, rloss, aloss = sae(xb, dead_mask=dead_mask)
                    loss = rloss + aux_alpha * aloss
            else:
                _xhat, z, rloss, aloss = sae(xb, dead_mask=dead_mask)
                loss = rloss + aux_alpha * aloss
            loss.backward()
            with torch.no_grad():
                if sae.W_dec.grad is not None:
                    dot = (sae.W_dec.grad * sae.W_dec).sum(dim=1, keepdim=True)
                    sae.W_dec.grad.sub_(dot * sae.W_dec)
            opt.step()
            sched.step()
            sae.normalize_decoder()

            with torch.no_grad():
                fired = (z > 0).any(dim=0)
                steps_since_fire = torch.where(fired, torch.zeros_like(steps_since_fire), steps_since_fire + 1)

    with torch.no_grad():
        tot_var = (X - X.mean(dim=0, keepdim=True)).pow(2).sum().item()
        err_sum = 0.0
        l0_sum = 0.0
        fire_counts = torch.zeros(n_latents, dtype=torch.long, device=device)
        for s in range(0, n, 4096):
            xb = X[s : s + 4096]
            pre = sae.encode_pre(xb)
            vals, idx = torch.topk(pre, k=sae.k, dim=-1)
            vals = F.relu(vals)
            z = torch.zeros_like(pre).scatter(-1, idx, vals)
            x_hat = z @ sae.W_dec + sae.b_pre
            err_sum += (xb - x_hat).pow(2).sum().item()
            l0_sum += (vals > 0).float().sum().item()
            fire_counts.index_add_(0, idx.reshape(-1), (vals.reshape(-1) > 0).long())
        alive = int((fire_counts >= 5).sum().item())
        stats = {
            "r2": round(1.0 - err_sum / max(1e-12, tot_var), 4),
            "mean_l0": round(l0_sum / max(1, n), 2),
            "alive_latents": alive,
            "dead_latents": n_latents - alive,
            "train_s": round(time.time() - t0, 2),
        }
    return sae, stats


@torch.no_grad()
def analyze_latents(
    sae: TopKSAE,
    X: torch.Tensor,
    metas: list[dict[str, Any]],
    *,
    target_source: str = "target",
    reference_source: str = "reference",
    min_fires: int = 20,
    min_groups: int = 5,
    examples_per_latent: int = 12,
) -> list[dict[str, Any]]:
    """Score alive SAE latents by cross-group breadth, activation plateau, and target/reference lift."""
    n = len(metas)
    m = sae.n_latents

    top_idx_all = torch.empty((n, sae.k), dtype=torch.int32, device="cpu")
    top_val_all = torch.empty((n, sae.k), dtype=torch.float32, device="cpu")
    for s in range(0, n, 4096):
        xb = X[s : s + 4096]
        vals, idx = torch.topk(sae.encode_pre(xb), k=sae.k, dim=-1)
        top_idx_all[s : s + len(xb)] = idx.to(torch.int32).cpu()
        top_val_all[s : s + len(xb)] = F.relu(vals).cpu()

    is_target = np.array([str(mt.get("source", "")) == target_source for mt in metas], dtype=bool)
    is_ref = np.array([str(mt.get("source", "")) == reference_source for mt in metas], dtype=bool)
    if not is_target.any():
        is_target = ~is_ref if is_ref.any() else np.ones(n, dtype=bool)

    turns = np.array([float(mt.get("turn_idx", 0)) for mt in metas], dtype=np.float32)
    dlgs = np.array([bool(mt.get("is_dialogue")) for mt in metas], dtype=bool)
    rel_pos = np.array([float(mt.get("rel_pos", 0.5)) for mt in metas], dtype=np.float32)

    n_target = max(1, int(is_target.sum()))
    n_ref = max(1, int(is_ref.sum())) if is_ref.any() else 0
    global_turn_mean = float(turns.mean()) if n > 0 else 0.0

    idx_np = top_idx_all.numpy()
    val_np = top_val_all.numpy()
    nz_rows, nz_cols = np.where(val_np > 0.0)
    nz_lids = idx_np[nz_rows, nz_cols]
    nz_vals = val_np[nz_rows, nz_cols]

    order = np.argsort(nz_lids, kind="mergesort")
    nz_lids, nz_rows, nz_vals = nz_lids[order], nz_rows[order], nz_vals[order]
    bounds = np.searchsorted(nz_lids, np.arange(m + 1))

    features: list[dict[str, Any]] = []
    eps = 1e-4

    for fid in range(m):
        a, b = int(bounds[fid]), int(bounds[fid + 1])
        cnt = b - a
        if cnt < min_fires:
            continue
        r_idx = nz_rows[a:b]
        vals = nz_vals[a:b]

        group_counts = Counter(str(metas[int(i)]["group"]) for i in r_idx)
        n_groups = len(group_counts)
        if n_groups < min_groups:
            continue
        probs = np.array(list(group_counts.values()), dtype=np.float64) / cnt
        entropy = float(-np.sum(probs * np.log(probs)) / math.log(n_groups)) if n_groups > 1 else 0.0

        r_target = float(is_target[r_idx].sum()) / n_target
        r_ref = (float(is_ref[r_idx].sum()) / n_ref) if n_ref > 0 else 0.0
        enrich = ((r_target + eps) / (r_ref + eps)) if n_ref > 0 else 1.0
        turn_mean = float(turns[r_idx].mean())

        v_ord = np.argsort(-vals)
        top_mean_act = float(vals[v_ord[: min(25, len(v_ord))]].mean())
        seen_grp: set[str] = set()
        examples: list[dict[str, Any]] = []
        for pos in v_ord:
            mt = metas[int(r_idx[pos])]
            grp = str(mt["group"])
            if grp in seen_grp:
                continue
            seen_grp.add(grp)
            examples.append(
                {
                    "act": round(float(vals[pos]), 3),
                    "src": str(mt.get("_src", "")),
                    "group": grp,
                    "source": str(mt.get("source", "")),
                    "stratum": str(mt.get("stratum", "")),
                    "turn": int(mt.get("turn_idx", 0)),
                    "dlg": bool(mt.get("is_dialogue")),
                    "text": str(mt.get("text", "")),
                }
            )
            if len(examples) >= examples_per_latent:
                break

        act10 = float(examples[9]["act"]) if len(examples) >= 10 else 0.0
        act1 = float(examples[0]["act"]) if examples else 0.0
        features.append(
            {
                "latent_id": fid,
                "fire_count": cnt,
                "fire_rate": round(cnt / max(1, n), 5),
                "n_groups": n_groups,
                "group_entropy": round(entropy, 3),
                "top25_act": round(top_mean_act, 3),
                "act10": round(act10, 3),
                "plateau_ratio": round(act10 / act1, 5) if act1 > 0 and act10 > 0 else 0.0,
                "rate_target": round(r_target, 5),
                "rate_reference": round(r_ref, 5),
                "enrich_target_vs_ref": round(enrich, 2),
                "dlg_share": round(float(dlgs[r_idx].mean()), 3),
                "rel_pos_mean": round(float(rel_pos[r_idx].mean()), 3),
                "turn_mean": round(turn_mean, 1),
                "turn_delta": round(turn_mean - global_turn_mean, 1),
                "examples": examples,
            }
        )

    return features


def _layer_artifacts_complete(mode_dir: Path, layer: int) -> bool:
    return calibration_path(mode_dir, layer).is_file() and all(
        (mode_dir / f"{prefix}_L{layer:02d}.{ext}").is_file()
        for prefix, ext in (("sae", "pt"), ("features", "json"), ("summary", "json"))
    )


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_sae_microscope(
    act_dirs: list[tuple[str, Path]],
    out_dir: Path,
    *,
    layers: list[int] | None = None,
    n_latents: int = 2048,
    k: int = 16,
    epochs: int = 12,
    batch_size: int = 2048,
    lr: float = 4e-4,
    min_words: int = 3,
    min_fires: int = 20,
    min_groups: int = 5,
    target_source: str = "target",
    reference_source: str = "reference",
    device: str | None = None,
    gpus: list[int] | None = None,
    seed: int = 42,
    layer_chunk_size: int = 4,
    exclude_groups: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Train independent layer SAEs, resuming from each layer's saved artifacts."""
    use_layers = layers if layers is not None else _read_manifest_layers(act_dirs[0][1])
    mode_dir = out_dir / f"mean_M{n_latents}_k{k}"
    mode_dir.mkdir(parents=True, exist_ok=True)
    todo = [L for L in use_layers if not _layer_artifacts_complete(mode_dir, L)]
    if not todo:
        print(f"[discover] Reusing all {len(use_layers)} trained SAE layers.", flush=True)
    else:
        selected = list(dict.fromkeys(gpus or [])) if device is None else []
        selected = selected[: len(todo)]
        # Bound host memory across workers, with at least one layer per active GPU.
        chunk_size = max(1, layer_chunk_size // max(1, len(selected)))
        train_opts = {"n_latents": n_latents, "k": k, "epochs": epochs, "batch_size": batch_size, "lr": lr}
        analysis_opts = {
            "target_source": target_source,
            "reference_source": reference_source,
            "min_fires": min_fires,
            "min_groups": min_groups,
        }
        train = partial(
            _train_layers,
            act_dirs=act_dirs,
            mode_dir=mode_dir,
            chunk_size=chunk_size,
            min_words=min_words,
            exclude_groups=exclude_groups,
            seed=seed,
            train_opts=train_opts,
            analysis_opts=analysis_opts,
        )

        resumed = len(use_layers) - len(todo)
        with closing(TrainingProgress(len(use_layers), resumed, len(selected), n_latents)) as progress:
            if len(selected) > 1:
                # Contiguous ranges keep each worker's shard slices local.
                assignments = []
                for gpu, group in zip(selected, np.array_split(todo, len(selected))):
                    summary_layers = use_layers if gpu == selected[0] else None
                    # Each process sees just its own GPU at local index 0.
                    assignments.append((gpu, (group.tolist(), "cuda:0", summary_layers)))
                run_gpu_workers(train, assignments, out_dir / "logs", progress.update)
            else:
                if selected:
                    device = f"cuda:{selected[0]}"
                device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
                train(progress.update, todo, device, use_layers)

    rows = [json.loads((mode_dir / f"summary_L{L:02d}.json").read_text(encoding="utf-8")) for L in use_layers]
    if todo or not (out_dir / "summary.json").is_file():
        atomic_write_json(out_dir / "summary.json", rows, indent=2)
    return rows


def _train_layers(
    report,
    todo_layers,
    device,
    summary_layers,
    *,
    act_dirs,
    mode_dir,
    chunk_size,
    min_words,
    exclude_groups,
    seed,
    train_opts,
    analysis_opts,
):
    dev = torch.device(device)
    named_multi = len(act_dirs) > 1 and len({nm for nm, _ in act_dirs}) > 1
    metas, shard_plan = load_activation_metas(
        act_dirs, min_words=min_words, override_source_with_name=named_multi, exclude_groups=exclude_groups
    )
    if not metas or not shard_plan:
        raise ValueError("No eligible sentence activations found in the provided directories.")

    F_cpu = build_confound_matrix(metas)
    if summary_layers is not None:
        source_counts = Counter(str(m.get("source", "")) for m in metas)

        atomic_write_json(
            mode_dir.parent / "corpus_stats.json",
            {
                "sentences": len(metas),
                "groups": len({m["group"] for m in metas}),
                "layers": summary_layers,
                "sources": [{"label": lbl, "sentences": cnt} for lbl, cnt in source_counts.most_common()],
            },
            indent=2,
        )

    for c_start in range(0, len(todo_layers), chunk_size):
        layer_chunk = todo_layers[c_start : c_start + chunk_size]
        loaded = load_layers_from_shards(shard_plan, layers=layer_chunk)
        for L in layer_chunk:
            tl = time.time()
            raw = loaded.pop(L)
            X_clean, mu_raw = residualize_confounds(raw, F_cpu, device=dev)
            layer_seed = derive_sae_seed(seed, L)
            sae, stats = train_topk_sae(X_clean, seed=layer_seed, **train_opts)
            feats = analyze_latents(sae, X_clean, metas, **analysis_opts)
            del X_clean
            calibrate_layer(mode_dir, L, TopKSAEEncoder.from_sae(sae, mu_raw), raw)
            del raw

            _atomic_torch_save(
                {
                    "layer": int(L),
                    "mode": "mean",
                    "n_latents": sae.n_latents,
                    "k": sae.k,
                    "seed": int(layer_seed),
                    "mu": mu_raw.cpu(),
                    "stats": stats,
                    "state_dict": {k_: v_.cpu() for k_, v_ in sae.state_dict().items()},
                },
                mode_dir / f"sae_L{L:02d}.pt",
            )
            atomic_write_json(mode_dir / f"features_L{L:02d}.json", feats, indent=2)

            top_enrich = max((f["enrich_target_vs_ref"] for f in feats), default=1.0)
            top_act10 = max((f["act10"] for f in feats), default=0.0)
            row = {
                "mode": "mean",
                "layer": L,
                "seed": layer_seed,
                **stats,
                "n_valid_features": len(feats),
                "top_enrich": top_enrich,
                "top_act10": top_act10,
                "elapsed_s": round(time.time() - tl, 2),
            }
            atomic_write_json(mode_dir / f"summary_L{L:02d}.json", row, indent=2)
            report(row)
