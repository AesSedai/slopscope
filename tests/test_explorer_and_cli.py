"""Tests for `explorer/`, `manifest.py`, `rollout.py`, and the 5-command `cli.py`."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch

from slopscope.audit.calibration import load_approval_allowlist
from slopscope.capture.corpus import read_chats
from slopscope.cli import build_parser
from slopscope.discover.dedupe import dedupe_sae_directory
from slopscope.explorer.builder import build_explorer
from slopscope.explorer.ui.serve import Index, make_explorer_http_server
from slopscope.manifest import init_or_validate_run_manifest
from slopscope.rollout import generate_rollouts


def test_manifest_guards_only_incompatible_shapes_and_supports_force(tmp_path: Path):
    run_dir = tmp_path / "run1"
    init_or_validate_run_manifest(run_dir, model_id="org/m1", layers=[10, 11], seed=42, n_latents=32, k=4)

    # Hyperparameter tweaks (seed, n_latents, k) are allowed without error
    doc = init_or_validate_run_manifest(run_dir, model_id="org/m1", layers=[10, 11], seed=99, n_latents=64, k=8)
    assert doc["seed"] == 99 and doc["sae"]["n_latents"] == 64

    # Incompatible model_id or layers are guarded unless --force
    with pytest.raises(ValueError, match="incompatible activation shape"):
        init_or_validate_run_manifest(run_dir, model_id="org/m2", layers=[10, 11])
    with pytest.raises(ValueError, match="incompatible activation shape"):
        init_or_validate_run_manifest(run_dir, model_id="org/m1", layers=[10, 12])

    forced = init_or_validate_run_manifest(run_dir, model_id="org/m2", layers=[10, 12], force=True)
    assert forced["model_id"] == "org/m2" and forced["layers"] == [10, 12]


def test_explorer_build_audit_scores_and_remote_host_header(tmp_path: Path):
    sae_root = tmp_path / "sae"
    mode_dir = sae_root / "mean_M8_k2"
    mode_dir.mkdir(parents=True)
    (sae_root / "corpus_stats.json").write_text(
        json.dumps({"sentences": 100, "groups": 10, "sources": [{"label": "target", "sentences": 100}]}),
        encoding="utf-8",
    )

    w = torch.eye(8, 8)
    for L in (10, 11):
        torch.save(
            {"layer": L, "mode": "mean", "n_latents": 8, "k": 2, "state_dict": {"W_dec": w, "W_enc": w, "b_pre": torch.zeros(8), "b_enc": torch.zeros(8)}},
            mode_dir / f"sae_L{L:02d}.pt",
        )
        (mode_dir / f"summary_L{L:02d}.json").write_text(
            json.dumps({"mode": "mean", "layer": L, "r2": 0.62, "mean_l0": 2.0, "alive_latents": 8, "dead_latents": 0, "n_valid_features": 1, "top_enrich": 3.0, "top_act10": 0.65}),
            encoding="utf-8",
        )
        feats = [
            {
                "latent_id": 0,
                "fire_count": 40,
                "fire_rate": 0.4,
                "n_groups": 10,
                "group_entropy": 0.85,
                "top25_act": 0.72,
                "act10": 0.65,
                "plateau_ratio": 0.88,
                "rate_target": 0.4,
                "rate_reference": 0.1,
                "enrich_target_vs_ref": 4.0,
                "dlg_share": 0.1,
                "rel_pos_mean": 0.45,
                "turn_mean": 2.0,
                "turn_delta": 0.3,
                "examples": [
                    {"act": 0.74 - 0.01 * i, "src": "target", "group": f"grp_{i}", "source": "target", "stratum": "", "turn": 1, "dlg": False, "text": f"The heavy silence lingered in corridor {i}."}
                    for i in range(10)
                ],
            }
        ]
        (mode_dir / f"features_L{L:02d}.json").write_text(json.dumps(feats), encoding="utf-8")

    dedupe_sae_directory(sae_root, min_groups=5)
    audit_path = tmp_path / "audit.json"
    hit = [3, 1.5, "Held-out text."]
    latent = {
        "layer": 10, "latent_id": 0, "tier": "UNJUDGED", "n_z0": 20, "n_z10": 8,
        "scores": {"high_z_coherent": 0.95, "safe_to_suppress_broadly": 0.52},
        "hi_groups": 5, "hi_sample_groups": 1, "mid_groups": 3, "mid_sample_groups": 1,
        "scale": 0.5, "hi_hits": [hit], "mid_hits": [[7, 0.3, "Another sentence."]],
        "n_mid": 4, "redpen": {"pearson_r": 0.21, "strong_flagged": 6, "mid_flagged": 1},
    }
    scores = [0.1] * 42
    scores[3] = 0.97
    summary = {"n_probe_sents": 42, "redpen": {"threshold": 0.7, "n_flagged": 7}}
    evidence = {"by_latent": {"10.0": {"rows": [3]}}, "sentences": {"3": {"text": hit[2]}}}
    audit_path.write_text(json.dumps({
        "summary": summary, "latents": [latent], "redpen_scores": scores, "evidence": evidence,
    }))
    exp_dir = tmp_path / "explorer"
    report = build_explorer(sae_root, exp_dir, audit_path=audit_path)
    assert report["layers"] == [10, 11]
    overview = json.loads((exp_dir / "data" / "overview.json").read_text())
    assert overview["has_audit"] and "review" not in overview  # the server serves review.json live
    assert overview["has_evidence"]
    assert json.loads((exp_dir / "data" / "evidence.json").read_text()) == evidence
    assert {"id", "label", "about"} <= set(overview["lenses"][0])
    exported = json.loads((exp_dir / "data" / "audit.json").read_text())
    assert exported["redpen_scores"] == scores and exported["summary"] == summary
    audited = exported["by_latent"]
    assert audited["10.0"]["redpen"] == latent["redpen"]
    assert set(audited) == {"10.0"}
    assert audited["10.0"]["hi_hits"] == [hit]
    assert audited["10.0"]["mid_hits"] == latent["mid_hits"]
    assert (audited["10.0"]["hi_groups"], audited["10.0"]["hi_sample_groups"]) == (5, 1)
    assert (audited["10.0"]["mid_groups"], audited["10.0"]["mid_sample_groups"]) == (3, 1)
    assert audited["10.0"]["scores"] == {"high_z_coherent": 0.95}
    assert "tier" not in audited["10.0"]

    idx = Index(exp_dir / "index" / "mean.json")
    assert len(idx.search("heavy silence", regex=False)) == 2

    # Explorer HTTP server works with SSH-tunnel / remote Host headers (no 403 block!)
    srv = make_explorer_http_server(exp_dir, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/search?q=heavy+silence",
            headers={"Host": f"remote-devbox.internal:{port}"},
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            payload = json.loads(r.read().decode("utf-8"))
        assert len(payload["rows"]) == 2
        assert _call(port, "GET", "/data/evidence.json") == (200, evidence)
        # Without a review file the page is read-only and says so.
        assert _call(port, "GET", "/api/review") == (200, {"review": None, "readonly": True})
        assert _call(port, "PUT", "/api/review", {"latents": []})[0] == 409
    finally:
        srv.shutdown()
        srv.server_close()


def _call(port: int, method: str, path: str, body: Any = None, headers: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    hdrs = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"} if data is not None else {}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers={**hdrs, **(headers or {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_explorer_saves_every_decision_to_review_json(tmp_path: Path):
    site = tmp_path / "site"
    (site / "index").mkdir(parents=True)
    (site / "index" / "mean.json").write_text(json.dumps({
        "n": 0, "layer_start": {}, "ptr": [0], "act": [], "text": [], "group": [], "tag": [], "turn": [], "dlg": [],
        "texts": [], "groups": [], "text_postings": {"ptr": [0], "slots": []}, "group_postings": {"ptr": [0], "slots": []},
    }))
    review_path = tmp_path / "review.json"
    srv = make_explorer_http_server(site, host="127.0.0.1", port=0, review_out=review_path)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    good = {"schema": "slopscope-review/1", "latents": [{"layer": 10, "latent_id": 0, "label": "slow smile"}],
            "dropped": [{"layer": 11, "latent_id": 3}]}
    try:
        status, got = _call(port, "GET", "/api/review")
        assert status == 200 and got["review"] is None and not got["readonly"] and got["run"] == str(tmp_path)

        assert _call(port, "PUT", "/api/review", good) == (200, {"saved": True, "kept": 1, "dropped": 1, "set_aside": None})
        assert json.loads(review_path.read_text()) == good
        assert _call(port, "GET", "/api/review")[1]["review"] == good
        assert load_approval_allowlist(review_path) == [(10, 0)]  # build reads only the kept latents

        # Another site's page can't write, and neither can a plain form post.
        assert _call(port, "PUT", "/api/review", good, {"Origin": "https://example.com"})[0] == 403
        assert _call(port, "PUT", "/api/review", good, {"Content-Type": "text/plain"})[0] == 403
        # A bad body is refused and the saved file is left alone.
        both = {"latents": [{"layer": 1, "latent_id": 1}], "dropped": [{"layer": 1, "latent_id": 1}]}
        status, got = _call(port, "PUT", "/api/review", both)
        assert status == 400 and "both kept and dropped" in got["detail"]
        assert json.loads(review_path.read_text()) == good

        # A file the server can't read is reported, then kept beside the new one on the next save.
        review_path.write_text(json.dumps({"schema": "slopscope-review/1", "mode": "mean", "latents": []}))
        assert "problem" in _call(port, "GET", "/api/review")[1]
        status, got = _call(port, "PUT", "/api/review", good)
        assert status == 200 and Path(got["set_aside"]).is_file()
        assert json.loads(Path(got["set_aside"]).read_text())["mode"] == "mean"
        assert json.loads(review_path.read_text()) == good
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("bad_prompt", [
    {"id": "p", "prompt": "Old prompt form"},
    {"id": "p", "messages": [{"role": "assistant", "content": "An existing reply."}]},
    {"id": "p", "messages": [
        {"role": "assistant", "content": "An existing reply.", "target": True},
        {"role": "user", "content": "What happens next?"},
    ]},
])
def test_rollout_rejects_invalid_prompts_before_generation(tmp_path, bad_prompt):
    path = tmp_path / "prompts.jsonl"
    path.write_text(json.dumps(bad_prompt))
    with pytest.raises(ValueError, match="prompts.jsonl:1:"):
        generate_rollouts(
            prompts_jsonl=path, out_jsonl=tmp_path / "out.jsonl", vllm_urls=["unused"], model_name="m"
        )


def test_rollout_seed_spacing_and_chat_round_trip(tmp_path: Path):
    seen_seeds: list[int] = []

    class _RolloutMock(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            assert "return_token_ids" not in body
            assert body["messages"] in [
                [{"role": "user", "content": "One"}], [{"role": "user", "content": "Two"}]
            ]
            seen_seeds.append(int(body["seed"]))
            resp = json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": "The literal <think> stays here.", "reasoning_content": "Plan."}}]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = HTTPServer(("127.0.0.1", 0), _RolloutMock)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        prompts = tmp_path / "prompts.jsonl"
        prompts.write_text(
            "".join(
                json.dumps({"id": f"p{i}", "messages": [{"role": "user", "content": content}]}) + "\n"
                for i, content in enumerate(["One", "Two"])
            ),
            encoding="utf-8",
        )
        out = tmp_path / "rollouts.jsonl"
        stats = generate_rollouts(
            prompts_jsonl=prompts,
            out_jsonl=out,
            vllm_urls=[f"http://127.0.0.1:{port}/v1"],
            model_name="m",
            n_samples=120,
            workers=4,
            seed=10,
        )
        assert stats["written"] == 240
        assert len(set(seen_seeds)) == 240
        rows = list(read_chats([out]))
        assert len(rows) == 240
        assert rows[0]["messages"][-1] == {
            "role": "assistant", "content": "The literal <think> stays here.", "reasoning": "Plan.", "model_id": "m"
        }
        assert set(rows[0]) == {"id", "group", "source", "messages"}
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(shutil.which("node") is None, reason="Explorer JavaScript needs Node")
def test_explorer_marks_follow_displayed_latent_across_family_and_layer_views():
    core = Path(__file__).parents[1] / "src/slopscope/explorer/ui/core.js"
    subprocess.run(["node", "-e", """
        const assert = require("node:assert/strict");
        const c = require(process.argv[1]);
        const t = c.indexTable({
          lens_rows: { all: [0, 1], strong: [1] },
          n: 2, layer: [53, 56], family: [0, 0], families: { id: ["f"], peak: [0], boundary: [0] },
          cols: { latent_id: [1453, 1479], n_groups: [320, 214], group_entropy: [0.678, 0.725],
                  chain_len: [4, 4], act10: [1.005, 0.828], dlg_share: [0, 0], rel_pos_mean: [0.4, 0.5],
                  enrich_target_vs_ref: [1, 1], plateau_ratio: [0.9, 0.8] },
        });
        const rows = c.groupFamilies(t, c.select(t, { lens: "strong" })).rows;
        assert.deepEqual(rows, [1]);
        assert.throws(() => c.importReview({}, {latents: [{layer: 10, latent_id: 1, tier: "DROP"}]}));
        assert.throws(() => c.importReview({}, {mode: "mean", latents: []}));
        assert.deepEqual(c.exportReview({}), {schema: "slopscope-review/1", latents: [], dropped: []});
        const opts = { now: "today" };
        let marks = c.putMark({}, t, rows[0], { decision: "kept" }, opts);
        marks = c.putMark(marks, t, 0, { decision: "dropped" }, opts);
        marks = c.putMark(marks, t, 1, { label: "Chosen" }, opts);
        assert.equal(c.decisionOf(marks, "56.1479"), "kept");
        assert.equal(c.decisionOf(marks, "53.1453"), "dropped");
        assert.equal(c.decisionOf(marks, "1.1"), "undecided");
        assert.deepEqual(c.counts([0, 1], r => ["53.1453", "56.1479"][r], marks), {undecided: 0, kept: 1, dropped: 1, all: 2});
        const file = c.exportReview(marks);
        assert.equal(file.schema, 'slopscope-review/1');
        assert.deepEqual(file.latents.map(m => [m.layer, m.latent_id]), [[56, 1479]]);
        assert.deepEqual(file.dropped.map(m => [m.layer, m.latent_id]), [[53, 1453]]);
        assert.equal(file.latents[0].metrics.group_entropy, 0.725);
        assert.equal(file.latents[0].label, "Chosen");
        for (const key of ['status', 'selected', 'decision', 'tier', 'scores']) assert.ok(!(key in file.latents[0]));
        assert.deepEqual(c.exportReview(c.importReview({}, file)), file);
        marks = c.putMark(marks, t, 0, { decision: "" }, opts);
        assert.deepEqual(c.exportReview(marks).dropped, []);
        const state = { ...c.START, tab: 'features', view: 'survey', lens: 'strong', layer: 53, decision: 'kept', cur: '53.1453' };
        assert.deepEqual(c.fromHash(c.toHash(state), [53], [{id: 'strong'}]), state);
        const audit = { ...c.START, tab: 'features', lens: 'audit', sort: 'redpen-high' };
        assert.deepEqual(c.fromHash(c.toHash(audit), [53], []), audit);
        // links from before the redesign still open the same list and feature
        assert.deepEqual(c.fromHash('#browse?view=families&lens=audit&pin=53.1453', [53], []), { ...c.START, tab: 'features', lens: 'audit', cur: '53.1453' });
        const probes = [0, 1, 2, 3], r = i => [null, 0, -0.2, 0.3][i];
        c.sortProbe(probes, 'lens', r);
        assert.deepEqual(probes, [0, 1, 2, 3]);
        c.sortProbe(probes, 'redpen-high', r);
        assert.deepEqual(probes, [3, 1, 2, 0]);
        c.sortProbe(probes, 'redpen-low', r);
        assert.deepEqual(probes, [2, 1, 3, 0]);
    """, str(core)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Explorer JavaScript needs Node")
def test_explorer_samples_and_paints_evidence():
    core = Path(__file__).parents[1] / "src/slopscope/explorer/ui/core.js"
    subprocess.run(["node", "-e", r"""
        const assert = require("node:assert/strict");
        const c = require(process.argv[1]);
        // Highlights are code point offsets: an emoji before the span counts once, and a search mark stays separate.
        const text = "Oh 😀 the lamp hums softly";
        const span = { char_start: 9, char_end: 18 };  // "lamp hums"
        const runs = c.paint(text, span, c.matcher("hums", false));
        assert.equal(runs.map(([p]) => p).join(""), text);
        assert.deepEqual(runs.filter(([, f]) => f.emph).map(([p]) => p).join(""), "lamp hums");
        assert.deepEqual(runs.filter(([, f]) => f.mark).map(([p]) => p), ["hums"]);
        assert.deepEqual(c.paint(text, null, null), [[text, { mark: false, emph: false }]]);

        // The sample covers the highlighted-word groups in proportion and keeps the odd ones apart.
        const S = (t, group, hl) => ({ text: t, group, hits: { "7.1": hl === null ? { z: 1.5 } : { z: 2, highlight: hl } } });
        const at = (t, w) => ({ char_start: t.indexOf(w), char_end: t.indexOf(w) + w.length });  // ASCII: units = code points
        const lines = [
          ["The lamp hums.", "g1", "lamp"], ["A lamp glows.", "g2", "lamp"], ["Lamps flicker.", "g3", "Lamps"],
          ["The lamp dims.", "g4", "lamp"], ["Candles burn.", "g5", "Candles"], ["A candle gutters.", "g6", "candle"],
          ["The kettle sings.", "g7", "kettle"], ["No words here.", "g8", null],
        ];
        const ev = { sentences: {}, by_latent: { "7.1": { rows: [], counterexamples: [] } } };
        lines.forEach(([t, g, w], i) => { ev.sentences[i] = S(t, g, w ? at(t, w) : null); ev.by_latent["7.1"].rows.push(i); });
        const groups = c.wordGroups(ev, "7.1", ev.by_latent["7.1"].rows);
        assert.deepEqual(groups.groups.map(x => [x.word, x.forms, x.rows.length]), [["lamp", ["lamp", "lamps"], 4], ["candl", ["candles", "candle"], 2]]);
        assert.deepEqual(groups.rest, [6]);
        assert.deepEqual(groups.none, [7]);
        const sm = c.sample(ev, "7.1", 3);
        assert.equal(sm.total, 8);
        assert.deepEqual(sm.shown.map(r => ev.sentences[r].text), ["The lamp hums.", "A lamp glows.", "Candles burn."]);  // 4:2 gets 2:1
        assert.deepEqual(sm.odd, [6, 7]);
        // Matches whose highlights share no word go to the odd ones first; nothing is padded or invented.
        const lone = { sentences: { 0: S("One.", "a", { char_start: 0, char_end: 3 }) }, by_latent: { "7.1": { rows: [0] } } };
        assert.deepEqual(c.sample(lone, "7.1"), { shown: [], odd: [0], total: 1, rows: [0] });
        assert.deepEqual(c.sample({ sentences: {}, by_latent: {} }, "7.1"), { shown: [], odd: [], total: 0, rows: [] });
        assert.deepEqual(["drops", "dropping", "dropped", "glanced", "candles", "her"].map(c.foldWord), ["drop", "drop", "drop", "glanc", "candl", "her"]);
    """, str(core)], check=True)


def test_cli_five_commands_and_defaults():
    parser = build_parser()
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert set(sub_actions[0].choices.keys()) == {"discover", "audit", "review", "build", "score"}

    disc = parser.parse_args(["discover", "google/gemma-4-31b-it", "--input", "c.jsonl", "--run", "runs/g4"])
    assert "modes" not in vars(disc) and "reasoning_open" not in vars(disc)
    assert disc.force is False
    assert not {"max_candidates", "min_chain_len", "min_entropy", "min_act10"} & vars(disc).keys()

    aud = parser.parse_args(["audit", "runs/g4", "--probe", "probe.jsonl"])
    assert "mode" not in vars(aud) and aud.min_hi_hits == 4
    assert "candidates" not in vars(aud) and aud.judge_protocol is None
    assert parser.parse_args(["audit", "run", "--lens", "strong"]).lens == "strong"
    with pytest.raises(SystemExit):
        parser.parse_args(["audit", "run", "--lens", "strong", "--approved", "selection.json"])
    for protocol in ("openai", "systemone"):
        assert parser.parse_args(["audit", "run", "--judge-protocol", protocol]).judge_protocol == protocol

    rev = parser.parse_args(["review", "runs/g4", "--build-only"])
    assert rev.build_only is True

    for flag in ("--portable", "--accept-judge", "--tight-z-frac", "--tight-z05-frac"):
        with pytest.raises(SystemExit):
            parser.parse_args(["build", "runs/g4", flag])

    sc = parser.parse_args(["score", "runs/g4", "--serve", "--exclude-latents", "L18:619"])
    assert sc.serve is True and sc.port == 10592
    assert sc.exclude_latents == {(18, 619)}
    with pytest.raises(SystemExit):
        parser.parse_args(["score", "runs/g4", "--serve", "--exclude-latents", "wat"])
    for bad_args in (["--exclude-latents", "L18:619"], ["--serve", "--limit", "1"]):
        args = parser.parse_args(["score", "runs/g4", *bad_args])
        with pytest.raises(ValueError, match="--serve"):
            args.func(args)
