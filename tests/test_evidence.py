"""Review-only evidence and sentence attribution."""

from __future__ import annotations

import pytest
import torch

from slopscope.attribution import SentenceEvidence, token_drops
from slopscope.audit.evidence import build_evidence
from slopscope.audit.highlights import _project_window
from slopscope.sae.encoder import TopKSAEEncoder


class Tokens:
    parts = ("Prompt", " 🌙", " One", " eye", "brow", " rises", ",", " then", " drops", ".")

    def decode(self, ids, **kwargs):
        return "".join(self.parts[i] for i in ids)


def test_token_drops_match_recomputing_shifted_mean_for_each_omission():
    rng = torch.Generator().manual_seed(123)
    enc = TopKSAEEncoder(*(torch.randn(shape, generator=rng) for shape in [(7,), (7,), (8, 7), (8,)]), k=1)
    h = torch.randn((6, 7), generator=rng)
    expected = torch.stack(
        [
            enc.pre_activations(h.mean(0)) - enc.pre_activations(torch.cat((h[:i], h[i + 1 :])).mean(0))
            for i in range(len(h))
        ]
    )
    torch.testing.assert_close(token_drops(enc, h, [4, 2]), expected[:, [4, 2]])


def test_compact_highlight_respects_sentence_boundaries_and_whole_words():
    ids = list(range(10))
    text = "🌙 One eyebrow rises, then drops."
    s = SentenceEvidence(Tokens(), ids, (3, 10), (1, 10), text)
    # Token indices refer to the chat. Character indices refer to the original sentence.
    span = s.best_span([2, 1, 1, 0, 0, 0, 0])
    assert span == {"char_start": 6, "char_end": 19, "token_start": 3, "token_end": 6}
    assert text[span["char_start"] : span["char_end"]] == "eyebrow rises"
    assert not any(a <= 5 and b >= 8 for a, b, _, _ in s.windows)  # comma
    assert s.best_span([-1] * 7) is None
    skipped = SentenceEvidence(Tokens(), ids, (4, 10), (3, 10), "eyebrow rises, then drops.")
    assert skipped.best_span([4, 0, 0, 0, 0, 0]) is None  # skipped half of eyebrow
    assert not SentenceEvidence(Tokens(), ids, (3, 10), (3, 10), "unrelated text").windows


def test_replay_keeps_each_highlight_with_its_exact_hit():
    class Reader:
        def read_tokens(self, ids, project):
            h = torch.zeros(len(ids), 2)
            h[3:5, 0] = 1
            h[8, 1] = 1
            return {5: project(5, h)}

    meta = {
        "text": "🌙 One eyebrow rises, then drops.",
        "job_id": "a",
        "window_tokens": 10,
        "tok_start": 2,
        "tok_end": 10,
        "exact_tok_start": 1,
        "exact_tok_end": 10,
    }
    rows = [(11, meta, ["5.1", "5.0"])]
    enc = TopKSAEEncoder(torch.zeros(2), torch.zeros(2), torch.eye(2), torch.zeros(2))
    ids = list(range(10))
    spans = _project_window(Reader(), {5: enc}, Tokens(), ids, rows)
    assert [(row, key, meta["text"][s["char_start"] : s["char_end"]]) for row, key, s in spans] == [
        (11, "5.1", "drops"),
        (11, "5.0", "eyebrow"),
    ]
    with pytest.raises(ValueError, match="window differs"):
        _project_window(Reader(), {5: enc}, Tokens(), ids[:-1], rows)


def _metas(n):
    return [{"text": f"Example number {i}", "group": str(i)} for i in range(n)]


def test_distinctive_and_atypical_examples_cover_different_groups():
    metas = _metas(50)
    for i in range(6):
        metas[i]["text"] = f"Eyebrow arches {i}"
    metas[0]["group"] = metas[1]["group"]
    metas[9]["text"] = metas[8]["text"]
    # The strongest firings use unexpected wording. Top-z alone would give the reverse ordering.
    data = build_evidence(metas, {"2.9": {i: 1 + i / 10 for i in range(10)}, "3.0": {}})
    item = data["by_latent"]["2.9"]
    assert set(item) == {"rows", "counterexamples"}
    assert item["counterexamples"] == [6, 7]
    assert len(item["rows"]) == len(data["sentences"]) == 10
    assert data["by_latent"]["3.0"]["counterexamples"] == []
    assert data["n_highlights"] == 0


def test_two_way_coverage_spans_and_exclusive_examples_ignore_mid_band():
    metas = _metas(200)  # enough unseen sentences that 6 shared hits are far above chance
    a, b = "3.8", "4.2"
    profiles = {a: dict.fromkeys(range(8), 2.0), b: dict.fromkeys(range(2, 12), 2.0)}
    profiles[a][8] = 0.9
    metas[0]["group"] = metas[1]["group"]

    def highlight(sentences, metadata):
        for i in [2, 3]:
            for key, start in [(a, 0), (b, i - 1)]:
                sentences[i]["hits"][key]["highlight"] = {"token_start": start, "token_end": start + 2}

    result = build_evidence(metas, profiles, highlight)
    assert result["n_highlights"] == 4
    (pair,) = result["pairs"]
    assert pair["compared_spans"] == 2 and pair["overlapping_spans"] == 1
    assert (pair["coverage_a"], pair["coverage_b"]) == (6 / 8, 6 / 10)
    assert (pair["shared_hits"], pair["a_only_hits"], pair["b_only_hits"]) == (6, 2, 4)
    assert set(pair["shared"]) <= set(range(2, 8))
    assert pair["a_only"] == [0]
    assert pair["b_only"] == [9, 10, 11, 8]
    assert a not in result["sentences"][8]["hits"]


def test_related_features_form_one_batch_through_their_pairs():
    profiles = {
        key: dict.fromkeys(range(start, start + 10), 2.0)
        for key, start in [("1.0", 0), ("2.0", 2), ("3.0", 4), ("4.0", 100)]
    }
    data = build_evidence(_metas(200), profiles)
    assert data["groups"] == [["1.0", "2.0", "3.0"], ["4.0"]]  # a chain is one batch; a feature with no pair is alone
    assert len(data["pairs"]) == 3


def test_features_that_overlap_only_by_chance_are_not_paired():
    # Two broad features each fire on 60 of 100 sentences and share 30: fewer than chance (36) predicts.
    # Two narrow ones share 5 of their 6, about 14 times chance. Only the narrow pair is kept.
    profiles = {
        "1.0": dict.fromkeys(range(0, 60), 2.0),
        "2.0": dict.fromkeys(range(30, 90), 2.0),
        "3.0": dict.fromkeys(range(90, 96), 2.0),
        "4.0": dict.fromkeys(range(91, 97), 2.0),
    }
    data = build_evidence(_metas(100), profiles)
    assert [(p["a"], p["b"]) for p in data["pairs"]] == [("3.0", "4.0")]
    assert data["groups"] == [["1.0"], ["2.0"], ["3.0", "4.0"]]
