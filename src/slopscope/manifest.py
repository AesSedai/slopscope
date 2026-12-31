"""Run directory layout, lightweight `run.json` manifest, and shared SAE path helpers."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUN_SCHEMA = "slopscope-run/1"


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    text = json.dumps(payload, indent=indent, ensure_ascii=False) + ("\n" if indent is not None else "")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def find_sae_mode_dir(sae_root: Path) -> Path | None:
    """Locate `mean_M*_k*` (or `mean/`) inside an SAE output directory."""
    hits = sorted(sae_root.glob("mean_M*_k*"))
    if hits:
        return hits[-1]
    direct = sae_root / "mean"
    return direct if direct.is_dir() else None


def require_sae_mode_dir(sae_root: Path) -> Path:
    found = find_sae_mode_dir(sae_root)
    if found is None:
        raise FileNotFoundError(f"No SAE directory found under {sae_root}.")
    return found


def sae_ckpt_path(mode_dir: Path, layer: int) -> Path:
    p = mode_dir / f"sae_L{layer:02d}.pt"
    return p if p.is_file() else (mode_dir / f"sae_L{layer}.pt")


def sae_features_path(mode_dir: Path, layer: int) -> Path:
    p = mode_dir / f"features_L{layer:02d}.json"
    return p if p.is_file() else (mode_dir / f"features_L{layer}.json")


def list_sae_layers(
    mode_dir: Path,
    *,
    require_ckpt: bool = False,
    require_summary: bool = False,
) -> list[int]:
    """List sorted layer indices present in an SAE mode directory."""
    layers: list[int] = []
    for fp in sorted(mode_dir.glob("features_L*.json")):
        m = re.match(r"features_L(\d+)\.json$", fp.name)
        if not m:
            continue
        L = int(m.group(1))
        if require_ckpt and not sae_ckpt_path(mode_dir, L).is_file():
            continue
        if require_summary and not (
            (mode_dir / f"summary_L{L:02d}.json").is_file() or (mode_dir / f"summary_L{L}.json").is_file()
        ):
            continue
        layers.append(L)
    return sorted(set(layers))


@dataclass(frozen=True)
class RunLayout:
    """Canonical artifact locations inside a SlopScope run directory."""

    root: Path

    @property
    def manifest_path(self) -> Path:
        return self.root / "run.json"

    @property
    def corpus_dir(self) -> Path:
        return self.root / "corpus"

    @property
    def rollouts_path(self) -> Path:
        return self.corpus_dir / "rollouts.jsonl"

    @property
    def compiled_dir(self) -> Path:
        return self.corpus_dir / "compiled"

    @property
    def activations_dir(self) -> Path:
        return self.root / "activations"

    @property
    def sae_dir(self) -> Path:
        return self.root / "sae"

    @property
    def discovery_dir(self) -> Path:
        return self.root / "discovery"

    @property
    def probe_dir(self) -> Path:
        return self.root / "probe"

    @property
    def audit_path(self) -> Path:
        return self.root / "audit.json"

    @property
    def review_site_dir(self) -> Path:
        return self.root / "review"

    @property
    def review_json_path(self) -> Path:
        return self.root / "review.json"

    @property
    def bank_dir(self) -> Path:
        return self.root / "bank"

    @property
    def bank_path(self) -> Path:
        return self.bank_dir / "bank.safetensors"

    @property
    def bank_manifest_path(self) -> Path:
        return self.bank_dir / "manifest.json"

    def sae_mode_dir(self, n_latents: int, k: int) -> Path:
        return self.sae_dir / f"mean_M{int(n_latents)}_k{int(k)}"

    def resolve_sae_mode_dir(self) -> Path:
        manifest = load_run_manifest(self.root) if self.manifest_path.is_file() else {}
        sae_cfg = manifest.get("sae") or {}
        if "n_latents" in sae_cfg and "k" in sae_cfg:
            cand = self.sae_mode_dir(int(sae_cfg["n_latents"]), int(sae_cfg["k"]))
            if cand.is_dir():
                return cand
        return require_sae_mode_dir(self.sae_dir)


def load_run_manifest(run_dir: Path) -> dict[str, Any]:
    mp = Path(run_dir) / "run.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing run manifest: {mp}. Run `slopscope discover` first.")
    doc = json.loads(mp.read_text(encoding="utf-8"))
    if doc.get("schema") != RUN_SCHEMA:
        raise ValueError(f"Unsupported run manifest schema in {mp}: {doc.get('schema')!r}")
    return doc


def save_run_manifest(run_dir: Path, doc: dict[str, Any]) -> Path:
    mp = Path(run_dir) / "run.json"
    out = dict(doc)
    out["schema"] = RUN_SCHEMA
    out["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.setdefault("created_at", out["updated_at"])
    atomic_write_json(mp, out, indent=2)
    return mp


def init_or_validate_run_manifest(
    run_dir: Path,
    *,
    model_id: str,
    min_words: int = 3,
    skip_first_token: bool = True,
    seed: int = 42,
    n_latents: int = 2048,
    k: int = 16,
    layers: list[int] | None = None,
    holdout: float | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Create or update `run.json`, preserving the training split across resumes."""
    run_dir.mkdir(parents=True, exist_ok=True)
    mp = run_dir / "run.json"
    clean_layers = [int(x) for x in layers] if (layers is not None and all(int(x) >= 0 for x in layers)) else None

    if mp.is_file() and not force:
        doc = load_run_manifest(run_dir)
        mismatches: list[str] = []
        if doc.get("model_id") and doc["model_id"] != model_id:
            mismatches.append(f"model_id: existing={doc['model_id']!r} vs requested={model_id!r}")
        if clean_layers is not None and doc.get("layers") is not None:
            old_layers = [int(x) for x in doc["layers"]]
            if old_layers != clean_layers:
                mismatches.append(f"layers: existing={old_layers!r} vs requested={clean_layers!r}")
        if mismatches:
            raise ValueError(
                f"Cannot reuse run directory {run_dir} with incompatible activation shape "
                f"({'; '.join(mismatches)}). Use a new --run directory or pass --force."
            )
    else:
        doc = load_run_manifest(run_dir) if (mp.is_file() and force) else {"stages": {}}

    # Existing checkpoints without a saved split have already seen the full corpus.
    trained = any(RunLayout(run_dir).sae_dir.glob("*/sae_L*.pt"))
    saved = doc.get("holdout", {}).get("fraction", 0.0 if trained else 0.05)
    if holdout is None:
        holdout = saved
    if not 0 <= holdout < 1:
        raise ValueError("--holdout must be a fraction from 0 up to (but excluding) 1.")
    if trained and holdout != saved:
        raise ValueError(f"SAEs already trained with --holdout {saved}. Use a new --run to change the split.")
    if "holdout" not in doc or holdout != saved:
        doc["holdout"] = {"fraction": holdout}

    doc["model_id"] = model_id
    if clean_layers is not None or "layers" not in doc:
        doc["layers"] = clean_layers
    doc["min_words"] = int(min_words)
    doc["skip_first_token"] = bool(skip_first_token)
    doc["seed"] = int(seed)
    doc["sae"] = {
        "n_latents": int(n_latents),
        "k": int(k),
    }
    save_run_manifest(run_dir, doc)
    return doc


def record_stage(run_dir: Path, stage_name: str, stats: dict[str, Any]) -> dict[str, Any]:
    doc = load_run_manifest(run_dir)
    doc.setdefault("stages", {})[stage_name] = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **stats,
    }
    save_run_manifest(run_dir, doc)
    return doc
