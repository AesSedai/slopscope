"""Exercise automatic probes on a small captured corpus."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from slopscope.cli import main
from slopscope.manifest import init_or_validate_run_manifest, load_run_manifest
from slopscope.sae.calibration import calibration_path, load_calibration
from slopscope.sae.encoder import AuditedSAEBank, TopKSAEEncoder
from slopscope.sae.train import plan_holdout


def _capture(root, groups):
    init_or_validate_run_manifest(root, model_id="test", layers=[10])
    acts = root / "activations"
    (acts / "shards").mkdir(parents=True)
    (acts / "manifest.json").write_text(json.dumps({"layers": [10], "model_id": "test"}))
    values = torch.randn(len(groups), 1, 8, generator=torch.Generator().manual_seed(1)).half()
    with (acts / "sentences_meta.jsonl").open("w") as f:
        for i, group in enumerate(groups):
            row = {
                "shard_id": 0, "row_idx": i, "word_count": 5,
                "group": group, "job_id": str(i), "text": f"Test row {i}.",
            }
            print(json.dumps(row), file=f)
    save_file({"mean": values}, str(acts / "shards/shard_00000.safetensors"))
    return values[:, 0].float()


def _discover(run, *opts):
    main(
        [
            "discover",
            "test",
            "--run",
            str(run),
            "--sae-device",
            "cpu",
            "--n-latents",
            "8",
            "--k",
            "3",
            "--epochs",
            "1",
            "--min-fires",
            "1",
            "--min-groups",
            "1",
            *opts,
        ]
    )


def test_discovery_calibration_stays_fixed_across_probes(tmp_path):
    run = tmp_path / "run"
    groups = [f"g{i % 20}" for i in range(400)]
    rows = _capture(run, groups)
    _discover(run)
    split = load_run_manifest(run)["holdout"]
    assert split["fraction"] == 0.05
    assert (split["train_sentences"], split["probe_sentences"]) == (380, 20)
    (held,) = split["groups"]
    mask = torch.tensor([group == held for group in groups])
    mode = run / "sae/mean_M8_k3"
    checkpoint = mode / "sae_L10.pt"
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.testing.assert_close(ckpt["mu"], rows[~mask].mean(0))
    encoder = TopKSAEEncoder.from_checkpoint(ckpt)
    train_acts = encoder(rows[~mask]).numpy()
    medians = [float(np.median(col[col > 0])) if (col > 0).any() else 0 for col in train_acts.T]
    cal = load_calibration(mode, 10)
    assert cal["n_sentences"] == 380
    assert cal["med_act"] == pytest.approx(medians)
    assert cal["scale"] == pytest.approx(np.maximum(medians, 0.05))
    _discover(run, "--seed", "999")
    assert load_run_manifest(run)["holdout"] == split

    (run / "review.json").write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 0}]}))

    def check_bank():
        main(["build", str(run), "--allow-weak-evidence"])
        bank = AuditedSAEBank.load(run / "bank/bank.safetensors")
        torch.testing.assert_close(bank[10].encoder.mu, rows[~mask].mean(0))
        assert bank[10].scale_act.item() == pytest.approx(cal["scale"][0])
        return bank[10].standardized_excess(rows)[1]

    baseline = check_bank()  # No prior audit.
    main(["audit", str(run)])
    audit = json.loads((run / "audit.json").read_text())
    assert audit["summary"]["n_probe_sents"] == 20
    assert audit["summary"]["mu_source"] == "discovery_mean"
    (item,) = audit["latents"]
    assert item["n_z10"] == int((encoder(rows[mask])[:, 0] >= cal["scale"][0]).sum())
    assert item["scale"] == pytest.approx(cal["scale"][0])
    torch.testing.assert_close(check_bank(), baseline)
    fresh = tmp_path / "external"
    external = _capture(fresh, ["new"] * 60)
    main(["audit", str(run), "--probe", str(fresh / "activations")])
    external_audit = json.loads((run / "audit.json").read_text())
    assert external_audit["summary"]["n_probe_sents"] == 60
    (item,) = external_audit["latents"]
    assert item["scale"] == pytest.approx(cal["scale"][0])
    assert item["n_z10"] == int((encoder(external)[:, 0] >= cal["scale"][0]).sum())
    # A build only needs the saved discovery artifacts and optional audit report.
    (fresh / "activations").rename(fresh / "offline")
    (run / "activations").rename(run / "offline")
    torch.testing.assert_close(check_bank(), baseline)


def test_audit_and_build_require_complete_layers(tmp_path, monkeypatch):
    _capture(tmp_path, [f"g{i % 20}" for i in range(400)])
    _discover(tmp_path)
    mode = tmp_path / "sae/mean_M8_k3"
    missing = calibration_path(mode, 10)
    missing.unlink()
    run = str(tmp_path)
    (tmp_path / "review.json").write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 0}]}))
    monkeypatch.setattr("slopscope.cli._compile_and_capture", lambda **kw: pytest.fail("unexpected capture"))
    for args in (["audit", run], ["audit", run, "--probe", "fresh.jsonl"], ["build", run]):
        with pytest.raises(FileNotFoundError, match="Missing discovery calibration.*slopscope discover"):
            main(args)
        assert not missing.exists()


def test_train_on_all_when_no_group_fits(tmp_path, capsys):
    _capture(tmp_path, ["only"] * 40)
    _discover(tmp_path)
    assert "No whole group fits" in capsys.readouterr().out
    assert load_run_manifest(tmp_path)["holdout"]["groups"] == []
    (tmp_path / "review.json").write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 0}]}))
    with pytest.raises(FileNotFoundError, match="--probe"):
        main(["audit", str(tmp_path)])
    main(["build", str(tmp_path)])
    (entry,) = json.loads((tmp_path / "bank/manifest.json").read_text())["entries"]
    assert entry["n_probe_fire"] is None and entry["n_probe_z10"] is None


def test_resume_never_invents_a_holdout_after_training(tmp_path):
    _capture(tmp_path, list(map(str, range(40))))
    _discover(tmp_path)
    manifest = load_run_manifest(tmp_path)
    del manifest["holdout"]
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    _discover(tmp_path)
    assert load_run_manifest(tmp_path)["holdout"] == {"fraction": 0}
    with pytest.raises(ValueError, match="new --run"):
        _discover(tmp_path, "--holdout", "0.05")


@pytest.mark.parametrize("fraction, expected", [(0.1, 4), (0, 0)])
def test_custom_holdout_survives_resume_after_capture(tmp_path, fraction, expected):
    _capture(tmp_path, list(map(str, range(40))))
    _discover(tmp_path, "--holdout", str(fraction), "--stop-after", "capture")
    _discover(tmp_path)
    split = load_run_manifest(tmp_path)["holdout"]
    assert split["fraction"] == fraction
    assert split.get("probe_sentences", 0) == expected
    assert json.loads((tmp_path / "sae/corpus_stats.json").read_text())["sentences"] == 40 - expected
    with pytest.raises(ValueError, match="new --run"):
        _discover(tmp_path, "--holdout", "0.2")


def test_invalid_holdout_rejected_before_capture(tmp_path):
    for invalid in ("-0.1", "1", "nan"):
        with pytest.raises(ValueError, match="--holdout"):
            _discover(tmp_path, "--holdout", invalid, "--input", "unused.jsonl")


def test_group_budget_skips_oversized_groups(tmp_path):
    _capture(tmp_path, ["huge"] * 95 + ["small"] * 5)
    plan = plan_holdout(tmp_path / "activations", fraction=0.05, seed=42, min_words=3)
    assert plan["groups"] == ["small"]
    assert plan["probe_sentences"] == 5


def test_matching_reference_groups_stay_out_of_training_and_probe(tmp_path):
    groups = [f"g{i % 20}" for i in range(100)]
    target = _capture(tmp_path, groups)
    other = tmp_path / "other"
    ref = _capture(other, groups[::-1])
    (other / "activations").rename(tmp_path / "reference_activations")
    _discover(tmp_path)
    split = load_run_manifest(tmp_path)["holdout"]
    assert split["probe_sentences"] == 5
    mask = torch.tensor([group not in split["groups"] for group in groups])
    ckpt = torch.load(tmp_path / "sae/mean_M8_k3/sae_L10.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(ckpt["mu"], torch.cat([target[mask], ref[mask.flip(0)]]).mean(0))
    assert json.loads((tmp_path / "sae/corpus_stats.json").read_text())["sentences"] == 190
