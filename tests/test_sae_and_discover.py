"""Tests for `sae/` and `discover/`: TopKSAE training, TopKSAEEncoder autograd & scale invariance,
independent per-layer seeds, cohort enrichment, and cross-layer family chaining.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from slopscope.discover.dedupe import (
    _is_boundary_artifact,
    _text_hash,
    build_families,
    dedupe_sae_directory,
    merge_split_families,
)
from slopscope.sae.encoder import TopKSAE, TopKSAEEncoder
from slopscope.sae.progress import TrainingProgress
from slopscope.sae.train import (
    analyze_latents,
    derive_sae_seed,
    train_sae_microscope,
    train_topk_sae,
)


def _make_encoder(d_in: int = 24, n_latents: int = 48, k: int = 4) -> TopKSAEEncoder:
    torch.manual_seed(7)
    mu = torch.randn(d_in) * 2.0
    b_pre = torch.randn(d_in) * 0.05
    W_enc = torch.randn(n_latents, d_in)
    W_enc = W_enc / W_enc.norm(dim=1, keepdim=True)
    return TopKSAEEncoder(mu=mu, b_pre=b_pre, W_enc=W_enc, b_enc=torch.zeros(n_latents), k=k)


def test_topk_sae_encoder_sparsity_scale_invariance_and_autograd():
    enc = _make_encoder()
    torch.manual_seed(11)
    h = enc.mu + torch.randn(8, 24)
    act = enc(h)
    assert act.shape == (8, 48)
    assert int((act > 0).sum(dim=-1).max().item()) <= 4
    assert torch.allclose(act, enc(enc.mu + 3.5 * (h - enc.mu)), atol=1e-5)

    h_grad = (enc.mu + enc.W_enc[:4] * 3.0).detach().requires_grad_(True)
    loss = enc(h_grad)[:, :2].pow(2).sum()
    loss.backward()
    assert h_grad.grad is not None and torch.isfinite(h_grad.grad).all() and h_grad.grad.norm().item() > 0.0


def test_train_topk_sae_convergence():
    torch.manual_seed(0)
    atoms = torch.randn(8, 16)
    atoms = atoms / atoms.norm(dim=1, keepdim=True)
    X = torch.zeros(400, 16)
    for i in range(400):
        idx = torch.randperm(8)[:2]
        X[i] = atoms[idx[0]] + 0.6 * atoms[idx[1]] + 0.05 * torch.randn(16)
    X = X / X.norm(dim=1, keepdim=True)

    sae, stats = train_topk_sae(X, n_latents=32, k=4, epochs=15, batch_size=64, lr=2e-3)
    assert stats["r2"] > 0.70
    assert stats["alive_latents"] >= 8
    assert sae.W_dec.shape == (32, 16)


def test_independent_noise_sae_seeds_zero_fake_cross_layer_matches():
    d, n, m, k = 64, 256, 64, 4
    feats_by_layer: dict[int, dict[int, dict[str, Any]]] = {}
    wdecs_by_layer: dict[int, torch.Tensor] = {}
    metas = [
        {"group": f"g{i % 16}", "source": "target", "turn_idx": 0, "is_dialogue": False, "rel_pos": 0.5, "text": f"Random sentence {i} here."}
        for i in range(n)
    ]
    for L in (10, 11):
        gen = torch.Generator().manual_seed(1000 + L)
        X = torch.randn((n, d), generator=gen)
        X = X / X.norm(dim=1, keepdim=True)
        sae, _ = train_topk_sae(X, n_latents=m, k=k, epochs=5, batch_size=64, lr=1e-3, seed=derive_sae_seed(42, L))
        feats = analyze_latents(sae, X, metas, min_fires=5, min_groups=2)
        feats_by_layer[L] = {
            int(f["latent_id"]): {**f, "_hashes": {f"L{L}_{f['latent_id']}_{j}" for j in range(len(f["examples"]))}, "_boundary": False}
            for f in feats
        }
        w = sae.W_dec.detach().float()
        wdecs_by_layer[L] = w / w.norm(dim=1, keepdim=True).clamp_min(1e-8)

    same_idx_cos = float((wdecs_by_layer[10] * wdecs_by_layer[11]).sum(dim=1).mean().item())
    assert abs(same_idx_cos) < 0.15
    fams, _ = build_families(feats_by_layer, wdecs_by_layer)
    assert sum(1 for f in fams if f["chain_len"] >= 2) == 0


def test_cohort_enrichment_and_resume_preserves_summary(tmp_path: Path):
    # Single-file mixed cohorts must strictly separate target and reference rates
    X = torch.zeros(20, 8)
    X[:10, 0] = 1.0
    X[10:, 1] = 1.0
    sae = TopKSAE(8, 8, k=2)
    with torch.no_grad():
        sae.W_enc.copy_(torch.eye(8))
        sae.W_dec.copy_(torch.eye(8))
    metas = [
        {"group": f"g{i}", "source": ("target" if i < 10 else "reference"), "turn_idx": 0, "is_dialogue": False, "rel_pos": 0.5, "text": f"Row {i} text."}
        for i in range(20)
    ]
    by_id = {f["latent_id"]: f for f in analyze_latents(sae, X, metas, min_fires=5, min_groups=2)}
    assert by_id[0]["rate_target"] == pytest.approx(1.0) and by_id[0]["rate_reference"] == pytest.approx(0.0)
    assert by_id[1]["rate_target"] == pytest.approx(0.0) and by_id[1]["rate_reference"] == pytest.approx(1.0)

    # Named multi-directory cohorts + no-op resume preserving summary.json
    def _make_dir(name: str, bias_dim: int) -> Path:
        d = tmp_path / name
        (d / "shards").mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"layers": [10], "hidden_size": 16}), encoding="utf-8")
        torch.manual_seed(bias_dim + 1)
        H = torch.randn(40, 1, 16, dtype=torch.float16) * 0.2
        H[:, 0, bias_dim] += 3.0
        save_file({"mean": H}, str(d / "shards" / "shard_00000.safetensors"))
        with (d / "sentences_meta.jsonl").open("w", encoding="utf-8") as f:
            for i in range(40):
                f.write(json.dumps({"shard_id": 0, "row_idx": i, "word_count": 5, "group": f"g{i % 6}", "source": "same", "text": f"Row {name} {i} text."}) + "\n")
        return d

    d_tgt, d_ref = _make_dir("tgt", 0), _make_dir("ref", 1)
    sae_out = tmp_path / "sae"
    kw = {"layers": [10], "n_latents": 16, "k": 4, "epochs": 5, "batch_size": 32, "min_fires": 5, "min_groups": 3, "device": "cpu"}
    rows1 = train_sae_microscope([("target", d_tgt), ("reference", d_ref)], sae_out, **kw)
    assert len(rows1) == 1 and rows1[0]["top_enrich"] > 1.5
    rows2 = train_sae_microscope([("target", d_tgt), ("reference", d_ref)], sae_out, **kw)
    assert len(rows2) == 1 and len(json.loads((sae_out / "summary.json").read_text(encoding="utf-8"))) == 1

    dstats = dedupe_sae_directory(sae_out, min_groups=3)
    assert dstats["mean"]["compact_exported"] >= 1
    assert sorted(p.name for p in (sae_out / "dedup").glob("*.json")) == [
        "dedupe_stats.json", "families_mean.json", "families_mean_all.json",
    ]


def test_cross_layer_chaining_and_medoid_merge():
    def _feat(fid: int, texts: list[str], act: float = 0.8) -> dict[str, Any]:
        return {
            "latent_id": fid,
            "fire_count": 50,
            "fire_rate": 0.05,
            "n_groups": 6,
            "group_entropy": 0.85,
            "top25_act": act,
            "act10": act * 0.8,
            "enrich_target_vs_ref": 2.5,
            "dlg_share": 0.2,
            "rel_pos_mean": 0.5,
            "turn_mean": 3.0,
            "turn_delta": 0.4,
            "examples": [{"act": act, "text": t, "group": f"g{i}", "turn": 1, "dlg": False} for i, t in enumerate(texts)],
            "_hashes": {_text_hash(t) for t in texts},
            "_boundary": False,
        }

    shared_a = [f"A familiar silence settled over room {i}." for i in range(6)]
    shared_b = [f"Rain drummed softly against window {i}." for i in range(6)]
    feats = {
        10: {0: _feat(0, shared_a, 0.8), 1: _feat(1, shared_b, 0.6)},
        11: {0: _feat(0, shared_b, 0.65)},
        12: {1: _feat(1, shared_a, 0.82)},
        13: {0: _feat(0, shared_a, 0.79)},
    }
    e0, e1 = torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0, 0.0])
    wdecs = {
        10: torch.stack([e0, e1]),
        11: torch.stack([e1, e0]),
        12: torch.stack([e1, e0]),
        13: torch.stack([e0, e1]),
    }

    fams, _ = build_families(feats, wdecs)
    assert sorted(f["chain_len"] for f in fams) == [2, 3]

    split_copy = {
        **fams[0],
        "family_id": "mf_dup",
        "members": [{"layer": 14, "latent_id": 2, "enrich_target_vs_ref": 1.5}],
    }
    merged = merge_split_families([fams[0], split_copy], min_shared=3)
    assert len(merged) == 1 and merged[0]["merged_subchains"] == 2

    assert _is_boundary_artifact(_feat(9, ["<|custom_eos|> hello"] * 4), ("<|custom_eos|>",)) is True
    assert (
        _is_boundary_artifact(_feat(10, ["The lantern flickered in the cellar."] * 4), ("<|custom_eos|>",))
        is False
    )

def _chain(first_layer: int, *example_sets: str) -> dict[str, Any]:
    """Build an isolated chain. Its first layer is the peak, each letter is an example."""
    feats, weights = {}, {}
    for offset, examples in enumerate(example_sets):
        layer = first_layer + offset
        texts = [f"Chain {first_layer}"] + list(examples)
        feats[layer] = {0: {
            "group_entropy": 1.0, "n_groups": 10, "top25_act": 1.0 / (offset + 1),
            "examples": [{"text": t, "act": 1.0} for t in texts],
            "_hashes": {_text_hash(t) for t in texts},
        }}
        weights[layer] = torch.ones(1, 1)
    families, _ = build_families(feats, weights)
    family, = families
    return family


def test_split_chains_can_match_away_from_both_peaks():
    left = _chain(38, "p", "abc", "def", "g")
    right = _chain(48, "q", "ABC", "def")
    assert len(merge_split_families([left, right], min_shared=4)) == 2
    merged, = merge_split_families([left, right])
    assert merged["merged_subchains"] == 2
    assert merged["chain_len"] == 7
    assert [m["layer"] for m in merged["members"]] == [38, 39, 40, 41, 48, 49, 50]


@pytest.mark.parametrize(("left", "right"), [
    (("p", "abc", "def"), ("q", "ad", "be", "cf")),  # scattered examples
    (("p", "abc", "def"), ("q", "abcdef")),  # one member on one side
    (("p", "abc", "def", "g", "h"), ("q", "abc", "def")),  # fewer than half
    (("aaa", "bbb"), ("aaa", "bbb")),  # repeated text
])
def test_split_chains_need_independent_support_on_both_sides(left, right):
    chains = [_chain(10, *left), _chain(20, *right)]
    for order in (chains, chains[::-1]):
        assert len(merge_split_families(order)) == 2


def test_member_matches_do_not_propagate_or_cross_boundary_classes():
    first = _chain(10, "p", "abc", "def")
    bridge = _chain(20, "q", "abcghi", "defjkl")
    last = _chain(30, "r", "ghi", "jkl")
    boundary = _chain(40, "s", "abc", "def")
    boundary["is_boundary_artifact"] = True
    result = merge_split_families([first, bridge, last, boundary])
    assert [[m["layer"] for m in f["members"]] for f in result] == [
        [10, 11, 12, 20, 21, 22], [30, 31, 32], [40, 41, 42],
    ]


def test_only_declared_special_tokens_count_as_artifacts():
    from slopscope.discover.dedupe import _is_boundary_artifact

    markup = {"examples": [{"text": "Some <em>emphasis</em> here."}] * 5}
    assert not _is_boundary_artifact(markup, ("<turn|>",))
    control = {"examples": [{"text": "A real token <turn|>"}] * 5}
    assert not _is_boundary_artifact(control)
    assert _is_boundary_artifact(control, ("<turn|>",))


def _train_on_cpu(report, train, layers, device, summary_layers):
    """Exercise the real spawned-worker path without requiring multiple GPUs."""
    import os

    assert device == "cuda:0"
    physical_gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    train(lambda row: report({**row, "gpu": physical_gpu}), layers, "cpu", summary_layers)


def test_training_progress_caps_width_and_times_only_new_layers(capsys):
    progress = TrainingProgress(total=37, resumed=24, gpus=8, n_latents=2048)
    progress.update({
        "layer": 34, "r2": 0.6578, "alive_latents": 2042, "n_valid_features": 2013, "top_enrich": 1.0,
    })
    now = progress.created + 45
    for width in (60, 80, 220):
        lines = progress._lines(now, width)
        assert all(len(line) < width for line in lines)
        assert "Training SAEs on 8 GPUs" in lines[0]
        assert "ETA 09:00" in " ".join(lines) and "45.0 s/layer" in " ".join(lines)
        layers = next(line for line in lines if line.startswith("Layers"))
        assert "68%" in layers and "25 / 37" in layers
        assert len(layers.split("|")[1]) == 22
        assert any("L34" in line and "2,042/2,048 alive" in line for line in lines)
    assert progress._lines(now, 80) == progress._lines(now, 220)
    progress.close()
    log = capsys.readouterr().err
    assert "2,013 valid" in log and "\x1b" not in log and "\r" not in log


def test_discover_distributes_only_remaining_layers(tmp_path, monkeypatch, capsys):
    from slopscope.cli import main
    from slopscope.workers import run_gpu_workers

    acts = tmp_path / "activations"
    (acts / "shards").mkdir(parents=True)
    layers = [1, 2, 3, 4, 5]
    (acts / "manifest.json").write_text(json.dumps({"layers": layers, "hidden_size": 8}))
    save_file({"mean": torch.randn(25, 5, 8).half()}, str(acts / "shards/shard_00000.safetensors"))
    with (acts / "sentences_meta.jsonl").open("w") as f:
        for i in range(25):
            print(json.dumps({"shard_id": 0, "row_idx": i, "word_count": 4, "group": str(i)}), file=f)

    seen = {}

    def launch(target, assignments, log_dir, report):
        def track(row):
            seen[row["layer"]] = row["gpu"]
            report(row)

        run_gpu_workers(_train_on_cpu, [(gpu, (target, *args)) for gpu, args in assignments], log_dir, track)

    monkeypatch.setattr("slopscope.sae.train.run_gpu_workers", launch)
    args = [
        "discover",
        "fake",
        "--run",
        str(tmp_path),
        "--gpus",
        "1,4",
        "--n-latents",
        "8",
        "--epochs",
        "1",
        "--k",
        "2",
        "--stop-after",
        "train-sae",
    ]
    main(args)
    assert seen == {1: "1", 2: "1", 3: "1", 4: "4", 5: "4"}
    assert [r["layer"] for r in json.loads((tmp_path / "sae/summary.json").read_text())] == layers
    assert json.loads((tmp_path / "sae/corpus_stats.json").read_text())["layers"] == layers
    mode = tmp_path / "sae/mean_M8_k2"
    (mode / "summary_L02.json").unlink()
    (mode / "features_L04.json").unlink()
    (mode / "calibration_L05.json").unlink()
    seen.clear()
    main(args)
    assert seen == {2: "1", 4: "1", 5: "4"}
    seen.clear()
    (mode / "summary_L03.json").unlink()
    main([*args, "--sae-device", "cpu"])
    assert not seen and (mode / "summary_L03.json").exists()
    times = {f: f.stat().st_mtime_ns for f in mode.glob("sae_L*.pt")}
    capsys.readouterr()
    main(args)
    output = capsys.readouterr()
    assert "Reusing all 5 trained SAE layers" in output.out
    assert '"layers_ready": 5' in output.out
    assert "Training SAEs" not in output.err
    assert not seen
    assert all(f.stat().st_mtime_ns == saved for f, saved in times.items())
    for layer in layers:
        assert json.loads((mode / f"calibration_L{layer:02d}.json").read_text())["n_sentences"] == 24
