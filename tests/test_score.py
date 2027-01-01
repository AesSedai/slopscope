"""Tests for `score/`: shared `FrozenBankScorer`, streaming `score_jsonl_with_bank`, resident HTTP
`FrozenBankScorer` (`/health`, `/score_batch`), and exact numerical parity on clean metric keys.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import pytest
import torch
from torch import nn

from slopscope.sae.encoder import AuditedSAEBank, LayerBankEntry, TopKSAEEncoder
from slopscope.score.engine import aggregate_layer_excess, empty_score_metrics
from slopscope.score.scorer import score_jsonl_with_bank
from slopscope.score.server import FrozenBankScorer, make_scorer_http_server

EXPECTED_METRIC_KEYS = {
    "n_sents",
    "excluded_short",
    "hits",
    "hits_z1",
    "unique_hits",
    "z_max",
    "huber_sum",
    "huber_per_sent",
    "weighted_huber_sum",
    "weighted_huber_per_sent",
    "severity",
    "weighted_severity",
    "mean_hits_per_sentence",
    "sentences_with_strong_hit",
    "strong_hit_sentence_fraction",
    "sent_z_max",
    "sent_huber_sum",
    "sent_weighted_huber_sum",
    "top_hits",
    "hit_details",
}


class _TinyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 8, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        with torch.no_grad():
            for i in range(vocab):
                self.embed.weight[i].zero_()
                self.embed.weight[i, i % d] = 2.0
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


class _TinyWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _TinyLM()
        self.generation_config = type("GC", (), {"eos_token_id": [1]})()


class _WordTok:
    eos_token_id = 1
    unk_token_id = 0
    chat_template = None

    def __init__(self):
        self.vocab = {0: "<unk>", 1: "</s>", 2: "prompt ", 3: "One ", 4: "two ", 5: "three.", 6: "Short."}

    def encode(self, text, **kwargs):
        return {"One two three.": [3, 4, 5], "Short.": [6]}[text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab.get(int(i), "") for i in ids if not (skip_special_tokens and i in (0, 1)))

    def convert_tokens_to_ids(self, tok):
        return 0


def test_http_scorer_and_streaming_batch_scorer_exact_parity(tmp_path: Path):
    d = 8
    enc = TopKSAEEncoder(mu=torch.zeros(d), b_pre=torch.zeros(d), W_enc=torch.eye(d), b_enc=torch.zeros(d), k=2)
    entry = LayerBankEntry(
        layer=0,
        encoder=enc,
        target_ids=torch.tensor([3, 4], dtype=torch.long),
        tau_act=torch.tensor([0.0, 0.0]),
        scale_act=torch.tensor([0.5, 0.5]),
        w_dir=torch.tensor([1.0, 0.5]),
        names=["trope_a", "trope_b"],
    )
    bank_path = tmp_path / "bank.safetensors"
    AuditedSAEBank({0: entry}, meta={"model_id": "tiny", "min_words": 3, "skip_first_token": True}).save(bank_path)

    model = _TinyWrapper()
    tok = _WordTok()

    # 1. Resident HTTP scorer (`GET /health`, `POST /score_batch`)
    scorer = FrozenBankScorer(
        model_id="tiny",
        bank_path=bank_path,
        exclude_latents={(0, 4)},
        _model_and_tok=(model, tok),
    )
    srv = make_scorer_http_server(scorer, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok" and health["n_dirs"] == 2 and health["n_excluded"] == 1

        chats = [
            {"id": "r0", "messages": [{"role": "assistant", "content": "One two three."}]},
            {"id": "r1", "messages": [{"role": "assistant", "content": "Short."}]},
        ]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/score_batch",
            data=json.dumps({"items": chats}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            http_scores = json.loads(r.read().decode("utf-8"))["scores"]
    finally:
        srv.shutdown()
        srv.server_close()

    assert set(http_scores[0]["full"].keys()) == EXPECTED_METRIC_KEYS
    assert http_scores[0]["n_sents"] == 1
    assert http_scores[0]["full"]["weighted_huber_sum"] > 0.0
    assert http_scores[0]["filtered"]["hits"] < http_scores[0]["full"]["hits"]
    assert http_scores[0]["full"]["strong_hit_sentence_fraction"] == 1.0
    assert http_scores[0]["filtered"]["strong_hit_sentence_fraction"] == 0.0
    assert http_scores[0]["filtered"]["hit_details"] == []
    assert http_scores[0]["full"]["hit_details"][0]["highlights"] == [{
        "layer": 0, "latent_id": 4, "sentence": 0, "text": "One two three.",
        "char_start": 4, "char_end": 7, "token_start": 1, "token_end": 2,
    }]
    assert http_scores[1]["n_sents"] == 0 and http_scores[1]["excluded_short"] is True
    assert http_scores[1]["full"]["strong_hit_sentence_fraction"] == 0.0

    # 2. Streaming batch JSONL scorer (`score_jsonl_with_bank`) for the same two replies
    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    in_jsonl.write_text("".join(json.dumps(chat) + "\n" for chat in chats), encoding="utf-8")
    summary = score_jsonl_with_bank(
        model_id="tiny",
        bank_path=bank_path,
        input_jsonl=in_jsonl,
        out_jsonl=out_jsonl,
        _model_and_tok=(model, tok),
    )
    assert summary["n_records"] == 2 and summary["n_sentences"] == 1
    assert summary["mean_hits_per_sentence"] == 1.0
    assert summary["strong_hit_sentence_fraction"] == 1.0
    assert json.loads(out_jsonl.with_suffix(".summary.json").read_text()) == summary
    batch_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert batch_rows[0]["slopscope"] == http_scores[0]["full"]
    assert batch_rows[1]["slopscope"] == http_scores[1]["full"]


def test_strong_hits_count_each_sentence_once_before_rounding():
    def layer(i):
        return LayerBankEntry(
            layer=i, encoder=nn.Identity(), target_ids=torch.tensor([0]),
            tau_act=torch.zeros(1), scale_act=torch.ones(1), w_dir=torch.ones(1), names=[f"L{i}_0"],
        )

    bank = AuditedSAEBank({0: layer(0), 1: layer(1)})
    scores = aggregate_layer_excess(
        bank, {0: torch.tensor([[1.5], [0.99999], [1.0]]), 1: torch.tensor([[2.0], [0.4], [0.0]])},
        n_sents=3,
    )
    assert scores["hits_z1"] == 3
    assert scores["sentences_with_strong_hit"] == 2
    assert scores["strong_hit_sentence_fraction"] == 0.6667
    assert scores["mean_hits_per_sentence"] == 1.6667


def test_batch_means_weight_sentences_and_handle_empty_input(tmp_path, monkeypatch):
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    rows = [
        {"n_sents": 1, "hits": 4, "sentences_with_strong_hit": 1, "huber_sum": 8.0, "weighted_huber_sum": 4.0},
        {"n_sents": 3, "hits": 1, "sentences_with_strong_hit": 0, "huber_sum": 0.0, "weighted_huber_sum": 0.0},
        empty_score_metrics(excluded_short=True),
    ]
    monkeypatch.setattr(FrozenBankScorer, "__init__", lambda self, *args, **kwargs: None)

    def score_batch(self, items):
        return [{"full": rows[int(chat["id"])]} for chat in items]

    monkeypatch.setattr(FrozenBankScorer, "score_batch", score_batch)

    def score(ids):
        chats = ({"id": str(i), "messages": [{"role": "assistant", "content": "An example."}]} for i in ids)
        src.write_text("".join(json.dumps(c) + "\n" for c in chats))
        return score_jsonl_with_bank(model_id=None, bank_path=tmp_path / "unused", input_jsonl=src, out_jsonl=out)

    summary = score([0, 1, 2])
    assert summary["mean_hits_per_sentence"] == 1.25
    assert summary["strong_hit_sentence_fraction"] == 0.25
    assert summary["mean_huber_per_sent"] == 2.0
    assert summary["mean_weighted_huber_per_sent"] == 1.0
    assert "mean_hit_rate" not in summary
    for ids in ([], [2]):
        empty = score(ids)
        assert empty["mean_hits_per_sentence"] == empty["strong_hit_sentence_fraction"] == 0.0


def test_score_rejects_in_place_output_before_loading_model(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text("original")
    with pytest.raises(ValueError, match="separate"):
        score_jsonl_with_bank(model_id=None, bank_path=tmp_path / "unused", input_jsonl=path, out_jsonl=path)
    assert path.read_text() == "original"
