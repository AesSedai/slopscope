"""Build the offline HTML Trope Explorer from Top-K SAE outputs and deduped families (CPU only)."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from slopscope.manifest import list_sae_layers, require_sae_mode_dir

from .lenses import LENSES, Columns

UI_DIR = Path(__file__).resolve().parent / "ui"

SOURCE_COLS = (
    "latent_id",
    "fire_count",
    "n_groups",
    "group_entropy",
    "top25_act",
    "rate_target",
    "rate_reference",
    "enrich_target_vs_ref",
    "dlg_share",
    "rel_pos_mean",
    "turn_delta",
)
COLS = (*SOURCE_COLS, "act10", "plateau_ratio", "chain_len")
PLATEAU_RANK = 10
EXAMPLE_FIELDS = ("act", "text", "group", "tag", "turn", "dlg")
MAX_EXAMPLES = 16


def _clean(s: str) -> str:
    return " ".join(str(s).split()).encode("utf-8", "replace").decode("utf-8")


class Interner:
    """Assign consecutive integer IDs to distinct values in order of first appearance."""

    def __init__(self) -> None:
        self.ids: dict[Any, int] = {}

    def __call__(self, value: Any) -> int:
        return self.ids.setdefault(value, len(self.ids))

    def values(self) -> list[Any]:
        return list(self.ids)


@dataclass
class FeatureTable:
    layer: np.ndarray
    cols: Columns
    ptr: np.ndarray
    ex: dict[str, list[Any]]
    texts: list[str]
    groups: list[str]
    row_of: dict[tuple[int, int], int]
    family: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def n(self) -> int:
        return len(self.layer)


def plateau(act: np.ndarray, ptr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    act10 = np.zeros(len(ptr) - 1, dtype=np.float64)
    ratio = np.zeros(len(ptr) - 1, dtype=np.float64)
    rows = np.flatnonzero(np.diff(ptr) >= PLATEAU_RANK)
    act10[rows] = act[ptr[rows] + PLATEAU_RANK - 1]
    rows = rows[act[ptr[rows]] > 0]
    ratio[rows] = np.round(act10[rows] / act[ptr[rows]], 5)
    return act10, ratio


def build_table(features: dict[int, list[dict[str, Any]]], tags: Interner) -> FeatureTable:
    cols: dict[str, list[Any]] = {c: [] for c in SOURCE_COLS}
    ex: dict[str, list[Any]] = {k: [] for k in EXAMPLE_FIELDS}
    texts, groups = Interner(), Interner()
    layers, ptr, row_of = [], [0], {}

    for layer in sorted(features):
        for f in sorted(features[layer], key=lambda x: int(x["latent_id"])):
            key = (layer, int(f["latent_id"]))
            if key in row_of:
                raise ValueError(f"L{layer}: duplicate latent {key[1]}")
            exs = (f.get("examples") or [])[:MAX_EXAMPLES]
            row_of[key] = len(layers)
            layers.append(layer)
            for c in SOURCE_COLS:
                val = f.get(c, 0.0)
                if not math.isfinite(float(val)):
                    raise ValueError(f"L{layer} latent {key[1]}: {c} is not finite")
                cols[c].append(val)
            for e in exs:
                ex["act"].append(float(e.get("act", 0.0)))
                ex["text"].append(texts(_clean(e.get("text", ""))))
                ex["group"].append(groups(_clean(e.get("group", ""))))
                ex["tag"].append(tags((str(e.get("src", "")), str(e.get("source", "")), str(e.get("stratum", "")))))
                ex["turn"].append(int(e.get("turn", 0)))
                ex["dlg"].append(int(bool(e.get("dlg", False))))
            ptr.append(len(ex["act"]))

    cuts = np.array(ptr, dtype=np.int64)
    act10, ratio = plateau(np.array(ex["act"], dtype=np.float64), cuts)
    derived = {"act10": act10, "plateau_ratio": ratio, "chain_len": np.zeros(len(layers), dtype=np.int64)}
    return FeatureTable(
        layer=np.array(layers, dtype=np.int64),
        cols={**{c: np.array(v) for c, v in cols.items()}, **derived},
        ptr=cuts,
        ex=ex,
        texts=texts.values(),
        groups=groups.values(),
        row_of=row_of,
    )


def attach_families(t: FeatureTable, families: list[dict[str, Any]]) -> None:
    t.family = np.full(t.n, -1, dtype=np.int64)
    for i, f in enumerate(families):
        members = [(int(m["layer"]), int(m["latent_id"])) for m in f["members"]]
        if (int(f["peak_layer"]), int(f["peak_latent_id"])) not in members:
            raise ValueError(f"{f['family_id']}: peak latent is not a member")
        span = len({layer for layer, _ in members})
        if int(f["chain_len"]) != span:
            raise ValueError(f"{f['family_id']}: chain_len={f['chain_len']} != distinct layers {span}")
        for key in members:
            row = t.row_of.get(key)
            if row is None:
                raise ValueError(f"{f['family_id']}: L{key[0]} latent {key[1]} missing from features")
            if t.family[row] != -1:
                raise ValueError(f"{f['family_id']}: L{key[0]} latent {key[1]} assigned to two families")
            t.family[row] = i
            t.cols["chain_len"][row] = int(f["chain_len"])


def load_features(
    mode_dir: Path, layers: list[int], dedup_dir: Path, tags: Interner
) -> tuple[FeatureTable, list[dict[str, Any]]]:
    features = {
        layer: json.loads((mode_dir / f"features_L{layer:02d}.json").read_text(encoding="utf-8"))
        for layer in layers
    }
    families = json.loads((dedup_dir / "families_mean.json").read_text(encoding="utf-8"))
    table = build_table(features, tags)
    attach_families(table, families)
    return table, families


def lens_latents(mode_dir: Path, dedup_dir: Path, lens: str) -> list[tuple[int, int]]:
    """Pick the first matching member per visible family, in Explorer's default order."""
    layers = list_sae_layers(mode_dir, require_summary=True)
    table, families = load_features(mode_dir, layers, dedup_dir, Interner())
    chosen = {}
    for row in LENSES[lens].rows(table.cols):
        family = int(table.family[row])
        if family >= 0 and not families[family]["is_boundary_artifact"] and family not in chosen:
            chosen[family] = (int(table.layer[row]), int(table.cols["latent_id"][row]))
    return list(chosen.values())


def _column(values: np.ndarray) -> list[Any]:
    return [int(v) if v == int(v) else float(v) for v in values.tolist()]


def _postings(ids: list[int], n_values: int, ptr: np.ndarray) -> dict[str, list[int]]:
    if not ids:
        return {"ptr": [0] * (n_values + 1), "slots": []}
    a = np.array(ids, dtype=np.int64)
    row = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    code = row * MAX_EXAMPLES + np.arange(len(a)) - ptr[row]
    order = np.argsort(a, kind="stable")
    return {
        "ptr": np.searchsorted(a[order], np.arange(n_values + 1)).tolist(),
        "slots": code[order].tolist(),
    }


def _write_json(path: Path, payload: Any) -> int:
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(data)
    return len(data)


def build_explorer(
    sae_dir: Path,
    out_dir: Path,
    *,
    dedup_dir: Path | None = None,
    audit_path: Path | None = None,
    highlight_layers: list[int] | None = None,
) -> dict[str, Any]:
    """Build the self-contained HTML Trope Explorer bundle at `out_dir`."""
    t0 = time.time()
    dedup_root = dedup_dir if dedup_dir is not None else (sae_dir / "dedup")
    md = require_sae_mode_dir(sae_dir)
    layers = list_sae_layers(md, require_summary=True)
    if not layers:
        raise FileNotFoundError(f"No summary_L*.json + features_L*.json files found in {md}")

    hl_set = set(highlight_layers or [])
    summaries = []
    for L in layers:
        summary = json.loads((md / f"summary_L{L:02d}.json").read_text(encoding="utf-8"))
        summaries.append({**summary, "highlight": L in hl_set})

    tags = Interner()
    t, fams = load_features(md, layers, dedup_root, tags)
    stats = json.loads((dedup_root / "dedupe_stats.json").read_text(encoding="utf-8"))
    corpus_path = sae_dir / "corpus_stats.json"
    corpus_info = (
        json.loads(corpus_path.read_text(encoding="utf-8"))
        if corpus_path.is_file()
        else {"sentences": 0, "groups": 0, "sources": []}
    )

    hist = Counter(int(f["chain_len"]) for f in fams)
    chains = {str(k): hist[k] for k in sorted(hist)}

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / ".building"
    shutil.rmtree(tmp, ignore_errors=True)
    data_dir, index_dir = tmp / "data", tmp / "index"
    data_dir.mkdir(parents=True)
    index_dir.mkdir()

    tag_list = [{"src": src, "source": source, "stratum": stratum} for src, source, stratum in tags.values()]
    has_audit = audit_path is not None and audit_path.is_file()
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8")) if has_audit else {}
    sizes: dict[str, int] = {}
    sizes["data/overview.json"] = _write_json(
        data_dir / "overview.json",
        {
            "build_id": str(time.time_ns()),
            "has_audit": has_audit,
            "has_evidence": "evidence" in audit_doc,
            "lenses": [
                {"id": key, "label": lens.label, "about": lens.about, "metric": lens.metric}
                for key, lens in LENSES.items()
            ],
            "layers": layers,
            "highlight_layers": sorted(hl_set & set(layers)),
            "corpus": corpus_info,
            "tags": tag_list,
            "sae_dir": md.name,
            "dedupe": stats["mean"],
            "chain_length": chains,
            "summaries": summaries,
        },
    )

    browse = {
        "n": t.n,
        "lens_rows": {key: lens.rows(t.cols) for key, lens in LENSES.items()},
        "layer": t.layer.tolist(),
        "family": t.family.tolist(),
        "cols": {c: _column(v) for c, v in t.cols.items()},
        "families": {
            "id": [f["family_id"] for f in fams],
            "boundary": [int(bool(f.get("is_boundary_artifact"))) for f in fams],
        },
    }
    sizes["data/browse_mean.json"] = _write_json(data_dir / "browse_mean.json", browse)

    u_layers, first = np.unique(t.layer, return_index=True)
    index_obj = {
        "n": t.n,
        "ptr": t.ptr.tolist(),
        "layer_start": {str(int(L)): int(r) for L, r in zip(u_layers, first)},
        **{k: t.ex[k] for k in EXAMPLE_FIELDS},
        "texts": t.texts,
        "groups": t.groups,
        "text_postings": _postings(t.ex["text"], len(t.texts), t.ptr),
        "group_postings": _postings(t.ex["group"], len(t.groups), t.ptr),
    }
    sizes["index/mean.json"] = _write_json(index_dir / "mean.json", index_obj)

    if has_audit:
        from slopscope.audit.purity import AUDIT_QUESTIONS

        if "evidence" in audit_doc:
            sizes["data/evidence.json"] = _write_json(data_dir / "evidence.json", audit_doc["evidence"])
        audit_map = {
            f"{int(it['layer'])}.{int(it['latent_id'])}": {
                "judge_error": bool(it.get("judge_error")),
                "insufficient_high_z": bool(it.get("insufficient_high_z")),
                "scores": {k: v for k, v in (it.get("scores") or {}).items() if k in AUDIT_QUESTIONS},
                "n_z0": int(it.get("n_z0", 0)),
                "n_z10": int(it.get("n_z10", 0)),
                "scale": it.get("scale"),
                "hi_hits": it.get("hi_hits", []),
                "mid_hits": it.get("mid_hits", []),
                "hi_groups": it.get("hi_groups"),
                "mid_groups": it.get("mid_groups"),
                "hi_sample_groups": it.get("hi_sample_groups"),
                "mid_sample_groups": it.get("mid_sample_groups"),
                "n_mid": it.get("n_mid"),
                "redpen": it.get("redpen"),
            }
            for it in audit_doc.get("latents", [])
        }
        sizes["data/audit.json"] = _write_json(
            data_dir / "audit.json",
            {
                "summary": {
                    k: audit_doc["summary"][k] for k in ("n_probe_sents", "min_hi_hits", "judge_id", "lens", "redpen")
                    if k in audit_doc.get("summary", {})
                },
                "by_latent": audit_map,
                "redpen_scores": audit_doc.get("redpen_scores"),
            },
        )

    for name in ("data", "index"):
        shutil.rmtree(out_dir / name, ignore_errors=True)
        (tmp / name).rename(out_dir / name)
    tmp.rmdir()

    for src in sorted(UI_DIR.iterdir()):
        if src.is_file():
            shutil.copy(src, out_dir / src.name)

    return {
        "layers": layers,
        "sizes": sizes,
        "out_dir": str(out_dir),
        "elapsed_s": round(time.time() - t0, 2),
    }
