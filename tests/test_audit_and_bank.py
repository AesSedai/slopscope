"""Tests for probe measurement, independent judge estimates and selected latent banks."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from slopscope.audit.bank import build_audited_bank
from slopscope.audit.calibration import load_approval_allowlist
from slopscope.audit.judge import JudgeClient, OpenAIJudgeClient, SystemOneJudgeClient, _parse_json_scores
from slopscope.audit.purity import AUDIT_QUESTIONS, audit_candidate_latents, sample_hits
from slopscope.cli import _resolve_bank_and_model, main
from slopscope.manifest import RunLayout, init_or_validate_run_manifest
from slopscope.sae.calibration import calibrate_layer
from slopscope.sae.encoder import (
    AuditedSAEBank,
    LayerBankEntry,
    TopKSAEEncoder,
    compute_band_scales,
    compute_collinearity_weights,
)


def test_audit_questions_protocol_agnostic_and_judge_clients():
    assert set(AUDIT_QUESTIONS) == {
        "high_z_coherent", "mid_z_coherent", "is_genuine_slop_trope", "synonym_generalizing",
    }
    # AUDIT_QUESTIONS must be plain `dict[str, str]` with zero protocol-specific keys
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in AUDIT_QUESTIONS.items())

    received: dict[str, Any] = {}
    authorization = {}

    class _MockJudgeHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received[self.path] = body
            authorization[self.path] = self.headers.get("Authorization")
            if self.path == "/v1/systemone":
                ans = {k: {"noul": 0.85} for k in body["questions"]}
                resp = json.dumps({"answers": ans}).encode("utf-8")
            else:
                scores = {k: 0.9 for k in AUDIT_QUESTIONS}
                resp = json.dumps({"choices": [{"message": {"content": json.dumps(scores)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _MockJudgeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        s1 = SystemOneJudgeClient(base_url=base_url, model="s1-test", api_key="k")
        s1_scores = s1.score("sample state", AUDIT_QUESTIONS)
        assert s1_scores["high_z_coherent"] == 0.85
        # SystemOneJudgeClient wraps plain strings into `{"type": "noul", "instructions": ...}` internally
        sent_q = received["/v1/systemone"]["questions"]["high_z_coherent"]
        assert sent_q == {"type": "noul", "instructions": AUDIT_QUESTIONS["high_z_coherent"]}

        oa = OpenAIJudgeClient(base_url=base_url + "/v1/", model="oa-test", api_key="k")
        oa_scores = oa.score("sample state", AUDIT_QUESTIONS)
        assert oa_scores["high_z_coherent"] == 0.9
        assert authorization == {"/v1/systemone": "Bearer k", "/v1/chat/completions": "Bearer k"}
    finally:
        srv.shutdown()
        srv.server_close()

    parsed = _parse_json_scores(
        '```json\n{"a": 0.91, "b": "no", "c": true}\n```',
        ["a", "b", "c"],
    )
    assert parsed == {"a": 0.91, "b": 0.0, "c": 1.0}


class _SelectiveFailJudge(JudgeClient):
    def __init__(self, fail_marker: str = "FAIL_LATENT") -> None:
        self.prompts: list[str] = []
        self.fail_marker = fail_marker

    def score(self, state: str, questions: Any) -> dict[str, float]:
        self.prompts.append(state)
        if self.fail_marker in state:
            raise RuntimeError("transient upstream timeout")
        return {k: 0.92 for k in questions}


@pytest.fixture
def probe_run(tmp_path: Path):
    init_or_validate_run_manifest(tmp_path, model_id="org/test-model", layers=[10], n_latents=8, k=3)
    long_text = "Untruncated probe sentence " + ("alpha beta gamma delta " * 45) + "TAIL_TOKEN_1000"
    assert len(long_text) > 1000

    probe_dir = tmp_path / "probe"
    (probe_dir / "shards").mkdir(parents=True)
    (probe_dir / "manifest.json").write_text(
        json.dumps({"layers": [10], "hidden_size": 8, "model_id": "org/test-model", "skip_first_token": True}),
        encoding="utf-8",
    )
    H = torch.zeros(16, 1, 8, dtype=torch.float16)
    for i, val in enumerate([0.3, 0.35, 0.4, 0.45, 4.0, 5.0, 6.0, 8.0]):
        H[i, 0, 0] = val
        H[i, 0, 1] = val
        H[i, 0, 2] = 1.5
    for i in range(8, 16):
        H[i, 0, 0] = -3.1
        H[i, 0, 1] = -3.1
        H[i, 0, 3 + (i % 5)] = 2.5
    save_file({"mean": H}, str(probe_dir / "shards" / "shard_00000.safetensors"))
    with (probe_dir / "sentences_meta.jsonl").open("w", encoding="utf-8") as f:
        for i in range(16):
            f.write(
                json.dumps(
                    {
                        "shard_id": 0,
                        "row_idx": i,
                        "word_count": 6,
                        "group": f"g{i}",
                        "text": long_text if i == 0 else f"Probe sentence {i} here.",
                    }
                )
                + "\n"
            )

    sae_dir = tmp_path / "sae" / "mean_M8_k3"
    sae_dir.mkdir(parents=True)
    w = torch.eye(8, 8)
    torch.save(
        {"layer": 10, "mode": "mean", "mu": torch.zeros(8), "n_latents": 8, "k": 3,
         "state_dict": {"W_dec": w, "W_enc": w, "b_pre": torch.zeros(8), "b_enc": torch.zeros(8)}},
        sae_dir / "sae_L10.pt",
    )
    discovery = torch.tensor([[1, 1, 2, 0, 0, 0, 0, 0]], dtype=torch.float32)
    encoder = TopKSAEEncoder.from_checkpoint(sae_dir / "sae_L10.pt")
    calibrate_layer(sae_dir, 10, encoder, torch.cat([discovery, -discovery]))

    return probe_dir, sae_dir, long_text


def test_audit_replays_only_probe_jobs_with_hits(tmp_path, probe_run, monkeypatch):
    probe, _, _ = probe_run
    layout = RunLayout(tmp_path)
    layout.review_json_path.write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 0}]}))
    jobs = layout.compiled_dir / "probe" / "compiled_jobs.jsonl"
    jobs.parent.mkdir(parents=True)
    jobs.write_text("".join(json.dumps({"job_id": j, "messages": [j]}) + "\n" for j in ["a", "b", "unused"]))
    path = probe / "sentences_meta.jsonl"
    metas = [json.loads(line) for line in path.read_text().splitlines()]
    for i, m in enumerate(metas):
        m.update(job_id="a" if i % 2 else "b", window_tokens=10+i)
    path.write_text("".join(json.dumps(m) + "\n" for m in metas))

    def workers(target, assignments, log_dir, report):
        assert [gpu for gpu, _ in assignments] == [2, 3]
        assert {messages[0] for _, args in assignments for messages, _ in args[0]} == {"a", "b"}
        for _, args in assignments:
            for _, rows in args[0]:
                report([(i, key, {"char_start": 0, "char_end": 4}) for i, _, keys in rows for key in keys])

    monkeypatch.setattr("slopscope.audit.highlights.run_gpu_workers", workers)
    main(["audit", str(tmp_path), "--gpus", "2-3"])
    doc = json.loads(layout.audit_path.read_text())
    n = doc["latents"][0]["n_z10"]
    assert doc["evidence"]["n_highlights"] == n > 0
    assert len(doc["evidence"]["by_latent"]["10.0"]["rows"]) == n
    main(["audit", str(tmp_path)])
    cpu = json.loads(layout.audit_path.read_text())
    assert cpu["evidence"]["n_highlights"] == 0
    assert cpu["evidence"]["by_latent"] == doc["evidence"]["by_latent"]


def test_judge_sample_prioritizes_groups_before_repeat_hits():
    groups = ["a"] * 90 + list("bcdefghijklmn")
    z = np.linspace(2, 1, len(groups))
    chosen = sample_hits(np.arange(len(z)), z, groups, 10)
    assert len({groups[i] for i in chosen}) == len(chosen) == 10
    assert chosen[:3] == [0, 90, 91] and chosen[-1] == len(groups) - 1
    mid = sample_hits(np.arange(len(z)), z, groups, 4, previous={groups[i] for i in chosen})
    assert len({groups[i] for i in chosen + mid}) == 14
    few = sample_hits(np.arange(6), z, list("aaabbb"), 4)
    assert few == [0, 1, 3, 4]
    assert sample_hits(np.array([], dtype=int), z, groups, 10) == []


def test_audit_zero_truncation_graceful_judge_error_and_bank_calibration_reuse(tmp_path: Path, probe_run):
    probe_dir, _, long_text = probe_run
    cands = [
        {"mode": "mean", "layer": 10, "latent_id": 0, "name": "GOOD_LATENT", "base_exemplars": [long_text]},
        {"mode": "mean", "layer": 10, "latent_id": 1, "name": "FAIL_LATENT", "base_exemplars": ["other"]},
    ]
    judge = _SelectiveFailJudge()
    audit_path = tmp_path / "audit.json"
    aud = audit_candidate_latents(
        candidates=cands,
        probe_act_dir=probe_dir,
        layout=RunLayout(tmp_path),
        judge=judge,
        out_path=audit_path,
        min_hi_hits=4,
    )
    # audit.json IS written cleanly even though 1 judge call failed!
    assert audit_path.is_file()
    assert aud["summary"]["judge_errors"] == 1
    by_name = {x["name"]: x for x in aud["latents"]}
    assert by_name["GOOD_LATENT"]["scores"] == dict.fromkeys(AUDIT_QUESTIONS, 0.92)
    assert by_name["FAIL_LATENT"]["judge_error"] and "scores" not in by_name["FAIL_LATENT"]
    assert aud["summary"]["n_judged"] == 1 and "tier_counts" not in aud["summary"]
    assert all("tier" not in item for item in aud["latents"])
    assert any("TAIL_TOKEN_1000" in p for p in judge.prompts)

    # A previous report's decision and a failed judge cannot veto the selected pairs.
    aud["latents"][0]["tier"] = "DROP_PROTECT_CONTENT"
    aud["latents"][0]["scores"]["safe_to_suppress_broadly"] = 0.01
    audit_path.write_text(json.dumps(aud))
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"latents": [{"layer": 10, "latent_id": i} for i in (0, 1)]}))
    bank, manifest = build_audited_bank(
        approved_json=review, audit_path=audit_path, layout=RunLayout(tmp_path),
        out_path=tmp_path / "bank.safetensors",
    )
    assert bank[10].target_ids.tolist() == [0, 1]
    assert bank[10].tau_act.tolist() == [0, 0]
    assert bank[10].scale_act[0].item() == pytest.approx(by_name["GOOD_LATENT"]["scale"])
    assert "by_tier" not in manifest["meta"] and "accept_judge" not in manifest["meta"]
    assert all("bank_tier" not in row for row in manifest["entries"])


def test_grading_progress_counts_eligible_latents_and_preserves_retries(tmp_path, probe_run, capsys):
    probe_dir, _, _ = probe_run
    judge = _SelectiveFailJudge(fail_marker="L10:1")
    candidates = [{"layer": 10, "latent_id": i} for i in (0, 1, 6)]

    def run(selected):
        return audit_candidate_latents(
            candidates=selected, probe_act_dir=probe_dir, layout=RunLayout(tmp_path),
            out_path=tmp_path / "audit.json", judge=judge,
        )

    # Only two of the three latents have enough strong hits for judging.
    assert run(candidates)["summary"]["judge_errors"] == 1
    log = capsys.readouterr()
    assert "Grading: 100%" in log.err and "2/2" in log.err
    assert "ETA 00:00" in log.err and "latents/s" in log.err and "errors=1" in log.err
    assert "transient upstream timeout" in log.err
    assert "[audit] graded" not in log.out

    judge.prompts.clear()
    judge.fail_marker = "never"
    assert run(candidates)["summary"]["judge_errors"] == 0
    assert len(judge.prompts) == 1 and "L10:1" in judge.prompts[0]
    log = capsys.readouterr()
    assert "Grading: 100%" in log.err and "2/2" in log.err and "errors=0" in log.err
    assert not (tmp_path / "audit.partial.jsonl").exists()

    run(candidates[-1:])
    assert "Grading" not in capsys.readouterr().err


def test_local_audit_and_build_follow_review(tmp_path: Path, probe_run, monkeypatch):
    def unexpected_judge(**kwargs):
        pytest.fail("Local audit should not create a judge even with environment variables set")

    monkeypatch.setenv("SLOPSCOPE_JUDGE_URL", "http://unused")
    monkeypatch.setenv("SLOPSCOPE_JUDGE_MODEL", "unused")
    monkeypatch.setattr("slopscope.audit.judge.create_judge_client", unexpected_judge)
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"schema": "slopscope-review/1", "latents": [
        {"layer": 10, "latent_id": 1, "family_id": "f1", "label": "My selection"},
    ]}))
    main(["audit", str(tmp_path)])
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["summary"]["judge_id"] is None
    assert "redpen" not in audit["summary"] and "redpen_scores" not in audit
    assert audit["summary"]["n_judged"] == 0
    item, = audit["latents"]
    assert (item["layer"], item["latent_id"]) == (10, 1)
    assert "scores" not in item and "request_fingerprint" not in item
    assert item["hi_hits"] and item["mid_hits"]
    assert "TAIL_TOKEN_1000" in str(item["mid_hits"])
    assert not (tmp_path / "audit.partial.jsonl").exists()

    checkpoint = str(tmp_path / "checkpoints" / "test-model")
    init_or_validate_run_manifest(tmp_path, model_id=checkpoint, n_latents=8, k=3, force=True)
    main(["build", str(tmp_path)])
    bank_path = tmp_path / "bank" / "bank.safetensors"
    assert _resolve_bank_and_model(tmp_path, None) == (bank_path, checkpoint)
    assert _resolve_bank_and_model(bank_path, "local/model") == (bank_path, "local/model")
    result = json.loads((tmp_path / "bank" / "manifest.json").read_text())
    bank = AuditedSAEBank.load(bank_path)
    assert bank.meta["bank_sha256"] == result["meta"]["sha256"]
    for meta in (bank.meta, result["meta"]):
        assert meta["model_id"] == "test-model"
        assert "audit_source" not in meta and "approved_source" not in meta
    entry, = result["entries"]
    assert (entry["layer"], entry["latent_id"]) == (10, 1)
    assert entry["scale_act"] == item["scale"]
    assert entry["hi_coh"] is None

    other = tmp_path / "other.json"
    other.write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 0}]}))
    main(["audit", str(tmp_path), "--approved", str(other), "--min-hi-hits", "500"])
    result = json.loads((tmp_path / "audit.json").read_text())
    assert result["latents"][0]["latent_id"] == 0
    assert result["latents"][0]["insufficient_high_z"]
    with pytest.raises(ValueError, match="insufficient probe evidence"):
        main(["build", str(tmp_path), "--approved", str(other), "--min-hi-hits", "500"])


def test_redpen_compares_full_probe_without_changing_judgment(tmp_path, probe_run, monkeypatch):
    _, _, long_text = probe_run
    model_dir = tmp_path / "redpen"
    model_dir.mkdir()
    scores = np.array([0.1, 0.2, 0.8, 0.3, 0.7, 0.6, 0.95, 0.97] + [0.05] * 7 + [0.9])
    calls = []

    def score(path, texts):
        assert path == model_dir
        assert texts == [long_text] + [f"Probe sentence {i} here." for i in range(1, 16)]
        calls.append(path)
        return scores

    judge = _SelectiveFailJudge()
    monkeypatch.setattr("slopscope.audit.judge.create_judge_client", lambda **kwargs: judge)
    monkeypatch.setattr("slopscope.audit.redpen.score_sentences", score)
    (tmp_path / "review.json").write_text(json.dumps({"latents": [
        {"layer": 10, "latent_id": 1}, {"layer": 10, "latent_id": 2},
    ]}))
    args = ["audit", str(tmp_path), "--judge-protocol", "openai"]
    main(args)
    before = json.loads((tmp_path / "audit.json").read_text())
    prompts = list(judge.prompts)
    judge.prompts.clear()
    main([*args, "--redpen", str(model_dir)])
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert calls == [model_dir] and sorted(judge.prompts) == sorted(prompts) and prompts
    assert audit["redpen_scores"] == scores.tolist()
    assert audit["summary"]["redpen"] == {"model": "redpen", "threshold": 0.7, "n_flagged": 5}
    # The identity encoder sees normalized rows [x, x, 1.5, ...] and zeroes negative inputs.
    x = np.array([0.3, 0.35, 0.4, 0.45, 4, 5, 6, 8] + [0] * 8, dtype=np.float16).astype(float)
    z = x / np.sqrt(2 * x**2 + 1.5**2)
    assert audit["latents"][0]["redpen"] == {
        "strong_flagged": 3, "mid_flagged": 1, "pearson_r": pytest.approx(np.corrcoef(z, scores)[0, 1]),
    }
    for item in audit["latents"]:
        del item["redpen"]
    assert audit["latents"] == before["latents"]


def test_redpen_constant_inputs_have_no_correlation():
    from slopscope.audit.redpen import compare

    empty = np.array([], dtype=int)
    for x, y in [(np.zeros(4), np.arange(4)), (np.arange(4), np.ones(4))]:
        assert compare(x, y, empty, empty)["pearson_r"] is None


def test_redpen_ignores_padding_and_special_tokens_and_keeps_overflow(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from slopscope.audit.redpen import score_sentences

    def tokenize(batch, **kwargs):
        assert batch == ["short", "a long sentence"]
        assert kwargs["max_length"] == 128 and kwargs["return_overflowing_tokens"]
        return {
            "input_ids": torch.tensor([[9, -3, 9, 9], [9, -4, -2, 9], [9, 3, 9, 9]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0]]),
            "special_tokens_mask": torch.tensor([[1, 0, 1, 0], [1, 0, 0, 1], [1, 0, 1, 0]]),
            "overflow_to_sample_mapping": torch.tensor([0, 1, 1]),
        }

    class Model(torch.nn.Module):
        config = SimpleNamespace(label2id={"slop": 0, "clean": 1})

        def forward(self, input_ids, attention_mask):
            logits = torch.stack([input_ids, torch.zeros_like(input_ids)], dim=-1)
            return SimpleNamespace(logits=logits.float())

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenize)
    monkeypatch.setattr(AutoModelForTokenClassification, "from_pretrained", lambda *a, **kw: Model())
    scores = score_sentences(tmp_path, ["a long sentence", "short"])
    assert scores == pytest.approx(torch.sigmoid(torch.tensor([3.0, -3.0])).numpy())


@pytest.mark.parametrize("protocol", ["openai", "systemone"])
def test_audit_cli_judge_opt_in(tmp_path: Path, probe_run, monkeypatch, protocol: str):
    judge = _SelectiveFailJudge()

    def create_judge(**kwargs):
        assert kwargs["protocol"] == protocol
        assert kwargs["base_url"] == "http://localhost:10500"
        assert kwargs["api_key"] == "test-token"
        return judge

    monkeypatch.setattr("slopscope.audit.judge.create_judge_client", create_judge)
    (tmp_path / "review.json").write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 1}]}))
    main(["audit", str(tmp_path), "--judge-protocol", protocol,
          "--judge-url", "http://localhost:10500", "--judge-api-key", "test-token"])
    assert len(judge.prompts) == 1 and "L10:1" in judge.prompts[0]
    result = json.loads((tmp_path / "audit.json").read_text())
    assert result["summary"]["n_judged"] == 1
    main(["build", str(tmp_path)])
    entry, = json.loads((tmp_path / "bank" / "manifest.json").read_text())["entries"]
    assert (entry["layer"], entry["latent_id"]) == (10, 1)


def test_lens_audit_before_review_uses_displayed_member(tmp_path: Path, probe_run, monkeypatch):
    from slopscope.explorer.builder import build_explorer

    _, mode, _ = probe_run
    discovery = tmp_path / "discovery"
    discovery.mkdir()
    members = []
    for layer, strength in [(10, 0.81), (11, 0.96), (12, 0.60), (13, 0.81)]:
        # The family peak fails the entropy gate. The other best members tie.
        feature = {
            "latent_id": 1, "group_entropy": 0.6 if layer == 11 else 0.8, "n_groups": 20,
            "top25_act": strength, "examples": [{"act": strength, "text": "Example sentence."}] * 10,
        }
        (mode / f"features_L{layer}.json").write_text(json.dumps([feature]))
        (mode / f"summary_L{layer}.json").write_text("{}")
        members.append({"layer": layer, "latent_id": 1})
    family = {
        "family_id": "f", "peak_layer": 11, "peak_latent_id": 1,
        "is_boundary_artifact": False, "chain_len": 4, "members": members,
    }
    (discovery / "families_mean.json").write_text(json.dumps([family]))
    (discovery / "dedupe_stats.json").write_text('{"mean": {}}')

    judge = _SelectiveFailJudge()
    monkeypatch.setattr("slopscope.audit.judge.create_judge_client", lambda **kwargs: judge)
    main(["audit", str(tmp_path), "--lens", "strong", "--judge-protocol", "systemone"])
    assert len(judge.prompts) == 1 and "L10:1" in judge.prompts[0]
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["summary"]["lens"] == "strong"
    assert audit["summary"]["n_judged"] == 1
    assert not (tmp_path / "review.json").exists()
    with pytest.raises(FileNotFoundError, match="review.json"):
        main(["build", str(tmp_path)])

    build_explorer(mode.parent, tmp_path / "review", dedup_dir=discovery, audit_path=tmp_path / "audit.json")
    data = tmp_path / "review" / "data"
    rows = json.loads((data / "browse_mean.json").read_text())
    assert rows["lens_rows"]["strong"] == [0, 3, 2]
    assert rows["lens_rows"]["all"][0] == 0
    assert set(json.loads((data / "audit.json").read_text())["by_latent"]) == {"10.1"}

    review = tmp_path / "review.json"
    review.write_text(json.dumps({"schema": "slopscope-review/1", "latents": [{"layer": 10, "latent_id": 0}]}))
    with pytest.raises(ValueError, match="No families match"):
        main(["audit", str(tmp_path), "--lens", "enriched"])
    assert json.loads((tmp_path / "audit.json").read_text()) == audit
    assert load_approval_allowlist(review) == [(10, 0)]
    with pytest.raises(ValueError, match="audit report"):
        load_approval_allowlist(tmp_path / "audit.json")


def test_audit_requires_explicit_selection_before_capture(tmp_path: Path, monkeypatch):
    init_or_validate_run_manifest(tmp_path, model_id="test")
    monkeypatch.setattr("slopscope.cli._compile_and_capture", lambda **kw: pytest.fail("Unexpected capture"))
    args = ["audit", str(tmp_path), "--probe", "unused.jsonl"]
    with pytest.raises(FileNotFoundError, match="review.json"):
        main(args)
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"latents": []}))
    with pytest.raises(ValueError, match="No latents kept"):
        main(args)
    review.write_text(json.dumps({"latents": [{"layer": 1, "latent_id": 2}]}))
    with pytest.raises(ValueError, match="--judge-protocol"):
        main([*args, "--judge-model", "test"])


def test_review_rejects_ambiguous_decisions(tmp_path: Path):
    path = tmp_path / "review.json"
    pair = {"layer": 10, "latent_id": 0}
    for extra in ({"tier": "DROP"}, {"decision": "FULL"}, {"status": "watch"}, {"selected": False},
                  {"layer": True}, {"latent_id": -1}):
        path.write_text(json.dumps({"latents": [dict(pair, **extra)]}))
        with pytest.raises(ValueError):
            load_approval_allowlist(path)
    path.write_text(json.dumps({"schema": "slopscope-review/1", "latents": [pair, pair]}))
    assert load_approval_allowlist(path) == [(10, 0)]
    # Dropped latents are recorded for the next review session and never reach build.
    path.write_text(json.dumps({"latents": [pair], "dropped": [{"layer": 11, "latent_id": 4, "label": "x"}]}))
    assert load_approval_allowlist(path) == [(10, 0)]
    for bad in ({"latents": [pair], "dropped": [pair]}, {"latents": [pair], "dropped": {}}, {"latents": [pair], "mode": "mean"}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_approval_allowlist(path)


@pytest.mark.parametrize("checkpoint", [r"C:\models\my-model", "./my-model", "models/my-model"])
def test_direct_save_omits_local_paths(tmp_path, monkeypatch, checkpoint):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models/my-model").mkdir(parents=True)
    bank = AuditedSAEBank({}, meta={
        "model_id": checkpoint, "audit_source": "my-audit.json", "approved_source": "private.json",
    })
    path = tmp_path / "export.safetensors"
    bank.save(path)
    meta = AuditedSAEBank.load(path).meta
    assert meta["model_id"] == "my-model"
    assert "audit_source" not in meta and "approved_source" not in meta


def test_standalone_safetensors_bank(tmp_path, probe_run):
    review = tmp_path / "chosen.json"
    review.write_text(json.dumps({"latents": [{"layer": 10, "latent_id": 1}]}))
    path = tmp_path / "export" / "chosen.safetensors"
    manifest = tmp_path / "report.json"
    main(["build", str(tmp_path), "--approved", str(review),
          "--out", str(path), "--manifest", str(manifest)])
    assert manifest.is_file() and not (tmp_path / "bank").exists()
    with safe_open(str(path), framework="pt") as f:
        header = json.loads(f.metadata()["slopscope"])
        assert header["meta"]["schema"] == "slopscope-bank/2"
        assert "approved_source" not in header["meta"]
        assert f.get_tensor("entries.10.encoder.W_enc").dtype == torch.float16
        assert f.get_tensor("entries.10.target_ids").tolist() == [1]

    bank = AuditedSAEBank.load(path, map_location=torch.device("cpu"))
    assert bank.meta["model_id"] == "org/test-model"
    assert bank.layers == [10] and bank[10].encoder.k == 3
    assert bank[10].names == ["L10_1"]


def test_bank_rejects_wrong_formats(tmp_path):
    with pytest.raises(ValueError, match="safetensors"):
        AuditedSAEBank({}).save(tmp_path / "bank.pt")
    with pytest.raises(ValueError, match="safetensors"):
        AuditedSAEBank.load(tmp_path / "bank.pt")
    shard = tmp_path / "shard.safetensors"
    save_file({"mean": torch.zeros(2)}, str(shard))
    with pytest.raises(ValueError, match="Invalid SlopScope bank"):
        AuditedSAEBank.load(shard)


def test_audited_bank_collinearity_bands_and_differentiable_loss(tmp_path: Path):
    v0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    v1 = torch.tensor([0.99, (1.0 - 0.99**2) ** 0.5, 0.0, 0.0])
    v2 = torch.tensor([0.0, 0.0, 1.0, 0.0])
    w_col = compute_collinearity_weights(torch.stack([v0, v1, v2]))
    assert w_col[2].item() == pytest.approx(1.0) and w_col[0].item() < 0.6

    band_map, band_scales = compute_band_scales({10: torch.ones(4), 20: torch.ones(2), 30: torch.ones(1)}, n_bands=3)
    assert (band_map[10], band_map[20], band_map[30]) == (0, 1, 2)
    assert band_scales[2] > band_scales[1] > band_scales[0]

    enc = TopKSAEEncoder(mu=torch.zeros(4), b_pre=torch.zeros(4), W_enc=torch.eye(4), b_enc=torch.zeros(4), k=2)
    entry = LayerBankEntry(
        layer=10,
        encoder=enc,
        target_ids=torch.tensor([0, 1]),
        tau_act=torch.tensor([0.0, 0.5]),
        scale_act=torch.tensor([0.5, 0.5]),
        w_dir=torch.tensor([1.0, 0.8]),
        names=["first", "second"],
    )
    bank_path = tmp_path / "bank.safetensors"
    AuditedSAEBank({10: entry}).save(bank_path)
    loaded = AuditedSAEBank.load(bank_path)

    h_grad = torch.tensor([[1.0, 0.2, 0.0, 0.0]], requires_grad=True)
    slop_in, norm_in, _ = loaded[10].differentiable_loss(h_grad, ref_norms=h_grad.detach().norm(dim=-1) * 1.02)
    assert norm_in.item() == 0.0 and slop_in.item() > 0.0
    slop_out, norm_out, n_hits = loaded[10].differentiable_loss(h_grad, ref_norms=h_grad.detach().norm(dim=-1) * 0.70)
    assert norm_out.item() > 0.0 and n_hits.item() >= 1.0
    (slop_out + norm_out).backward()
    assert h_grad.grad is not None and h_grad.grad.norm().item() > 0.0
