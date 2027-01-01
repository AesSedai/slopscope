"""Measure discovery-calibrated latents on held-out replies and optionally judge the sampled hits."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from slopscope.manifest import RunLayout, atomic_write_json, sae_ckpt_path, sae_features_path
from slopscope.sae.calibration import CALIBRATION_SCHEMA, load_calibration
from slopscope.sae.encoder import TopKSAEEncoder
from slopscope.sae.train import load_activation_metas, load_layers_from_shards

from . import redpen
from .evidence import build_evidence
from .judge import JudgeClient

# Protocol-agnostic rubric mapping `question_key -> instructions`
AUDIT_QUESTIONS: dict[str, str] = {
    "high_z_coherent": (
        "YES if at least 75% of the HIGH-Z probe hits express the SAME underlying stylistic cliche, "
        "trope, or narrative formula as the target concept (valid synonyms, paraphrases, and different "
        "pronouns/names COUNT AS YES). NO if more than 25% of HIGH-Z hits are materially unrelated "
        "ordinary prose sharing only a surface function word or ambient mood."
    ),
    "mid_z_coherent": (
        "YES if at least 70% of the MID-Z probe hits (0.25 <= z < 1.0) ALSO express that same "
        "underlying cliche/trope or valid paraphrase. NO if the MID-Z band degrades into broad, "
        "unrelated ordinary prose or has no MID-Z hits showing the trope."
    ),
    "is_genuine_slop_trope": (
        "YES if the shared concept in the HIGH-Z hits is genuinely an overused LLM writing cliche, "
        "formulaic narrator tic, sycophantic/RLHF veneer, or repetitive stock phrasing. "
        "NO if the shared concept is ordinary concrete action, sensory detail, "
        "normal dialogue, domain knowledge, or necessary story/factual content."
    ),
    "synonym_generalizing": (
        "YES if the HIGH-Z hits demonstrate real semantic/paraphrase generalization across distinct "
        "wordings (not just one fixed literal word and not unrelated noise). NO otherwise."
    ),
}


def sample_hits(
    idxs: np.ndarray, z: np.ndarray, groups: list[str], limit: int, *, previous: set[str] | None = None,
) -> list[int]:
    """Take one hit per group per round, favoring groups unseen in the previous band."""
    seen = Counter()
    rounds = defaultdict(list)
    for i in idxs[np.argsort(-z[idxs], kind="stable")]:
        group = groups[i]
        rounds[seen[group], previous is not None and group in previous].append(int(i))
        seen[group] += 1

    picks = []
    for key in sorted(rounds):
        pool = rounds[key]
        slots = limit - len(picks)
        if len(pool) <= slots:
            picks.extend(pool)
            continue
        # Retain the strongest examples and cover the rest of the activation band.
        picks.extend(pool[:min(3, slots)])
        if slots > 3:
            picks.extend(pool[i] for i in np.linspace(3, len(pool) - 1, slots - 3, dtype=int))
        break
    return sorted(picks, key=lambda i: -z[i])


def _load_base_exemplars(sae_mode_dir: Path, layer: int) -> dict[int, list[str]]:
    fp = sae_features_path(sae_mode_dir, layer)
    if not fp.is_file():
        return {}
    out: dict[int, list[str]] = {}
    for r in json.loads(fp.read_text(encoding="utf-8")):
        exs = []
        for ex in (r.get("examples") or [])[:6]:
            txt = ex.get("text", "") if isinstance(ex, dict) else str(ex)
            if txt:
                exs.append(txt.strip().replace("\n", " "))
        out[int(r["latent_id"])] = exs
    return out


def format_audit_prompt(item: dict[str, Any], n_probe_sents: int) -> str:
    """Build the judge prompt for a single candidate latent (zero text truncation)."""
    lines = [
        f"=== SAE LATENT AUDIT: L{item['layer']}:{item['latent_id']} | name={item['name']} ===",
        (
            f"Probe hit counts (of {n_probe_sents} sentences): "
            f"z>0: {item['n_z0']}, z>=0.5: {item['n_z05']}, z>=1.0: {item['n_z10']}"
        ),
        (
            f"Distinct groups represented in the sample: HIGH-Z {item['hi_sample_groups']}, "
            f"MID-Z {item['mid_sample_groups']}."
        ),
    ]
    if item.get("base_exemplars"):
        lines.append("\n--- BASE SAE EXEMPLARS (what the latent represents) ---")
        lines.extend(f"  * {ex}" for ex in item["base_exemplars"])
    lines.append("\n--- HIGH-Z PROBE HITS (strongest firings; z>=1.0) ---")
    lines.extend(f"  [z={zv:.2f}] {txt}" for _, zv, txt in item["hi_hits"])
    if item["mid_hits"]:
        lines.append("\n--- MID-Z PROBE HITS (0.25 <= z < 1.0) ---")
        lines.extend(f"  [z={zv:.2f}] {txt}" for _, zv, txt in item["mid_hits"])
    else:
        lines.append("\n--- MID-Z PROBE HITS: (none) ---")
    return "\n".join(lines)


def audit_candidate_latents(
    *,
    candidates: list[dict[str, Any]],
    probe_act_dir: Path,
    probe_groups: set[str] | None = None,
    layout: RunLayout,
    out_path: Path,
    judge: JudgeClient | None = None,
    redpen_dir: Path | None = None,
    lens: str | None = None,
    min_words: int = 3,
    min_hi_hits: int = 4,
    workers: int = 16,
    layer_chunk_size: int = 4,
    highlight: Callable | None = None,
) -> dict[str, Any]:
    """Measure probe hits. Only an explicit judge receives the samples and assigns grades."""
    t0 = time.monotonic()
    metas, shard_plan = load_activation_metas(
        [("probe", probe_act_dir)], min_words=min_words, include_groups=probe_groups
    )
    if not metas:
        raise ValueError(f"No probe sentences found in {probe_act_dir}")

    if not candidates:
        raise ValueError("No latents selected for audit.")
    texts = [str(r.get("text", "")).strip().replace("\n", " ") for r in metas]
    groups = [r["group"] for r in metas]
    n_sents = len(texts)

    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        if c.get("mode", "mean") != "mean":
            raise ValueError("Only mean latents can be audited.")
        by_layer[int(c["layer"])].append(c)

    needed_layers = sorted(by_layer.keys())
    sae_mode_dir = layout.resolve_sae_mode_dir()
    chunk_sz = max(1, int(layer_chunk_size))
    redpen_scores = redpen.score_sentences(redpen_dir, texts) if redpen_dir is not None else None

    items: list[dict[str, Any]] = []
    profiles = {}
    batches = range(0, len(needed_layers), chunk_sz)
    for c_start in tqdm(batches, desc="Auditing layer batches", ncols=76, disable=len(batches) == 1):
        layer_chunk = needed_layers[c_start : c_start + chunk_sz]
        loaded = load_layers_from_shards(shard_plan, layers=layer_chunk)
        for L in layer_chunk:
            H_L = loaded.pop(L).float()
            cal = load_calibration(sae_mode_dir, L)
            enc = TopKSAEEncoder.from_checkpoint(sae_ckpt_path(sae_mode_dir, L))
            with torch.no_grad():
                enc_acts = enc(H_L)
            base_exs = _load_base_exemplars(sae_mode_dir, L) if judge is not None else {}

            for cand in by_layer[L]:
                lid = int(cand["latent_id"])
                if not 0 <= lid < enc_acts.shape[1]:
                    raise ValueError(f"Unknown latent L{L} #{lid} in review.")
                scale = cal["scale"][lid]
                z = enc_acts[:, lid].numpy().astype(np.float64) / scale
                idx_z025 = np.where((z >= 0.25) & (z < 1.0))[0]
                idx_z10 = np.where(z >= 1.0)[0]
                profiles[f"{L}.{lid}"] = {int(i): float(z[i]) for i in np.flatnonzero(z >= 0.5)}

                hi_sample = sample_hits(idx_z10, z, groups, 10)
                hi_groups = {groups[i] for i in hi_sample}
                mid_sample = sample_hits(idx_z025, z, groups, 8, previous=hi_groups)
                items.append(
                    {
                        "mode": "mean",
                        "layer": L,
                        "latent_id": lid,
                        "name": str(cand.get("name", f"L{L}_{lid}")),
                        "bank_group": str(cand.get("bank_group", "approved")),
                        "mu_source": "discovery_mean",
                        "med_act": cal["med_act"][lid],
                        "scale": scale,
                        "n_z0": int(np.count_nonzero(z > 0)),
                        "n_z05": int(np.count_nonzero(z >= 0.5)),
                        "n_z10": len(idx_z10),
                        "n_mid": len(idx_z025),
                        "hi_groups": len({groups[i] for i in idx_z10}),
                        "mid_groups": len({groups[i] for i in idx_z025}),
                        "hi_sample_groups": len(hi_groups),
                        "mid_sample_groups": len({groups[i] for i in mid_sample}),
                        "insufficient_high_z": len(idx_z10) < min_hi_hits,
                        "max_z": round(float(z.max()), 3),
                        "base_exemplars": list(cand.get("base_exemplars") or base_exs.get(lid, []))[:5],
                        "hi_hits": [(i, round(float(z[i]), 2), texts[i]) for i in hi_sample],
                        "mid_hits": [(i, round(float(z[i]), 2), texts[i]) for i in mid_sample],
                    }
                )
                if redpen_scores is not None:
                    items[-1]["redpen"] = redpen.compare(redpen_scores, z, idx_z10, idx_z025)

    # Encoding is grouped by layer. Show the results in the original lens or review order.
    order = {(int(c["layer"]), int(c["latent_id"])): i for i, c in enumerate(candidates)}
    items.sort(key=lambda item: order[item["layer"], item["latent_id"]])
    # The evidence keeps the same order, so its groups (review batches) come in review order too.
    profiles = dict(sorted(profiles.items(), key=lambda kv: order[tuple(map(int, kv[0].split(".")))]))
    evidence = build_evidence(metas, profiles, highlight)
    partial_path = out_path.with_name(out_path.stem + ".partial.jsonl")
    judge_id = None
    judge_errors = 0
    if judge is not None:
        judge_id = f"{type(judge).__name__}:{getattr(judge, 'model', '')}:{getattr(judge, 'endpoint', '')}"
        judge_errors = _judge_hits(items, judge, judge_id, n_sents, sae_mode_dir, partial_path, workers)

    summary = {
        "n_latents": len(items),
        "lens": lens,
        "n_probe_sents": n_sents,
        "mode": "mean",
        "min_words": int(min_words),
        "min_hi_hits": int(min_hi_hits),
        "calibration_schema": CALIBRATION_SCHEMA,
        "mu_source": "discovery_mean",
        "scale_source": "discovery",
        "sae_mode_dir_name": sae_mode_dir.name,
        "judge_id": judge_id,
        "n_judged": sum("scores" in item for item in items),
        "judge_errors": judge_errors,
        "related_pairs": len(evidence["pairs"]),
        "highlights": evidence["n_highlights"],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    result = {"summary": summary, "latents": items, "evidence": evidence}
    if redpen_scores is not None:
        summary["redpen"] = {
            "model": redpen_dir.name,
            "threshold": redpen.THRESHOLD,
            "n_flagged": int(np.count_nonzero(redpen_scores >= redpen.THRESHOLD)),
        }
        # The first field in each sampled hit indexes this array.
        result["redpen_scores"] = redpen_scores.tolist()
    atomic_write_json(out_path, result, indent=2)

    if judge is not None and judge_errors == 0 and partial_path.is_file():
        partial_path.unlink()
    elif judge_errors > 0:
        print(
            f"[audit] WARN wrote {out_path} with {judge_errors} judge failure(s). "
            f"repeat the same audit command to retry failed items using {partial_path}.",
            flush=True,
        )
    return result


def _judge_hits(
    items: list[dict[str, Any]],
    judge: JudgeClient,
    judge_id: str,
    n_sents: int,
    sae_mode_dir: Path,
    partial_path: Path,
    workers: int,
) -> int:
    """Grade only latents with enough probe evidence. Preserve successful grades on retries."""
    eligible = [i for i, item in enumerate(items) if item["n_z0"] and not item["insufficient_high_z"]]
    if not eligible:
        return 0

    cached_by_fp: dict[str, dict[str, float]] = {}
    if partial_path.is_file():
        for line in partial_path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            fp = row.get("request_fingerprint")
            scores = row.get("scores")
            if fp and row.get("error") is None and isinstance(scores, dict) and scores.keys() == AUDIT_QUESTIONS.keys():
                cached_by_fp[str(fp)] = scores

    judge_errors = 0

    def _grade(idx: int) -> tuple[int, dict[str, float] | None, str | None, str]:
        it = items[idx]
        prompt = format_audit_prompt(it, n_sents)
        request = f"{judge_id}\0{sae_mode_dir.name}\0mean\0{prompt}"
        req_fp = hashlib.blake2b(request.encode(), digest_size=12).hexdigest()
        if req_fp in cached_by_fp:
            return idx, cached_by_fp[req_fp], None, req_fp
        try:
            return idx, judge.score(prompt, AUDIT_QUESTIONS), None, req_fp
        except Exception as exc:  # noqa: BLE001 - keep failures in any judge client local to this latent
            return idx, None, f"{type(exc).__name__}: {exc}", req_fp

    partial_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=max(1, workers)) as ex,
        tqdm(
            total=len(eligible), desc="Grading", ncols=76, unit=" latents", postfix={"errors": 0},
            bar_format="{l_bar}{bar}| {n:,}/{total:,} [{elapsed}, ETA {remaining}, {rate_noinv_fmt}{postfix}]",
        ) as progress,
    ):
        futs = [ex.submit(_grade, i) for i in eligible]
        for fut in as_completed(futs):
            idx, sc, err, req_fp = fut.result()
            it = items[idx]
            it["request_fingerprint"] = req_fp
            if err is not None:
                judge_errors += 1
                it["judge_error"] = err
                progress.set_postfix(errors=judge_errors, refresh=False)
                if judge_errors == 1:
                    tqdm.write(f"[audit] WARN L{it['layer']}:{it['latent_id']} judge error: {err}", file=sys.stderr)
            else:
                it["scores"] = sc
                if req_fp and req_fp not in cached_by_fp:
                    with partial_path.open("a", encoding="utf-8") as pf:
                        pf.write(
                            json.dumps(
                                {
                                    "layer": it["layer"],
                                    "latent_id": it["latent_id"],
                                    "request_fingerprint": req_fp,
                                    "scores": it["scores"],
                                    "error": None,
                                }
                            )
                            + "\n"
                        )
            progress.update()

    return judge_errors
