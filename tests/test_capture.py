"""Chat input, sentence alignment, capture, and worker shard tests."""

from __future__ import annotations

import json
import os
from collections import UserDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from slopscope.capture.corpus import (
    compile_corpus_jsonl,
    normalize_record,
    read_chats,
    split_sentences_with_spans,
)
from slopscope.capture.extractor import (
    ActivationShardWriter,
    _merge_worker_outputs,
)
from slopscope.capture.plan import build_windows
from slopscope.capture.spans import (
    apply_first_token_policy,
    map_char_spans_to_token_spans,
    resolve_record_spans,
)
from slopscope.cli import main
from slopscope.models import SentenceReader, render_chat_tokens, special_tokens
from slopscope.models.decoder import discover_decoder_layers, resolve_layer_indices, text_config
from slopscope.sae.train import load_activation_metas, load_layers_from_shards

GEMMA4_DIR = Path(os.environ["SLOPSCOPE_TEST_GEMMA4_DIR"]) if os.environ.get("SLOPSCOPE_TEST_GEMMA4_DIR") else None


class _DummyByteBPETokenizer:
    """Slow subword + byte-split tokenizer exercising the prefix-decode binary search fallback."""

    def __init__(self, pieces: list[bytes]):
        self.pieces = pieces

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = b"".join(self.pieces[i] for i in ids if 0 <= i < len(self.pieces))
        return raw.decode("utf-8", errors="replace")


def test_pysbd_sentence_splitting_abbreviations_and_markdown():
    text = (
        "The rain came at last. She waited by the door. "
        "Dr. Vance met Ms. Lin at St. Jude Chapel. "
        "We need bread, milk, etc. Then we leave. "
        "Meet at 5 p.m. She arrived late.\n"
        "Short.\n"
        '*She leaned back slowly.* "You sure about that?"'
    )
    sents = split_sentences_with_spans(text, min_words=3)
    assert [s["text"] for s in sents] == [
        "The rain came at last.",
        "She waited by the door.",
        "Dr. Vance met Ms. Lin at St. Jude Chapel.",
        "We need bread, milk, etc.",
        "Then we leave.",
        "Meet at 5 p.m.",
        "She arrived late.",
        "*She leaned back slowly.*",
        '"You sure about that?"',
    ]
    for s in sents:
        assert text[s["char_start"] : s["char_end"]] == s["text"]
        assert s["word_count"] >= 3
    assert sents[-1]["is_dialogue"] is True
    assert sents[0]["sent_idx"] == 0
    assert sents[-1]["rel_pos"] == 1.0


def test_binary_search_fallback_with_split_multibyte_utf8_and_first_token_skip():
    emoji = "\U0001f525".encode("utf-8")
    pieces = [
        b"The ",
        b"forge ",
        b"burns ",
        emoji[:2],
        emoji[2:],
        b" bright.",
        b" ",
        b"Sparks ",
        b"scatter ",
        b"everywhere.",
    ]
    tok = _DummyByteBPETokenizer(pieces)
    ids = list(range(len(pieces)))
    sents = split_sentences_with_spans(tok.decode(ids), min_words=3)
    spans = map_char_spans_to_token_spans(
        tok, ids, [(s["char_start"], s["char_end"], s["text"]) for s in sents]
    )
    assert len(spans) == 2
    s0_dec = tok.decode(ids[spans[0][0] : spans[0][1]])
    assert "\ufffd" not in s0_dec and "\U0001f525" in s0_dec

    absolute = [(start + 12, end + 12) for start, end in spans]
    measured, exact, kept = apply_first_token_policy(absolute, answer_start_abs=12, skip_first_token=True)
    assert kept == [0, 1]
    assert apply_first_token_policy([(0, 3)], answer_start_abs=0, skip_first_token=False)[0] == [(0, 3)]
    assert exact[0][0] == 12
    assert measured[0][0] == 13
    assert measured[1] == exact[1]


def test_only_content_supplies_sentences():
    text = "Write the literal <think> tag here. Keep the tag </em>.<turn|>"
    job = normalize_record({"id": "test", "messages": [
        {"role": "assistant", "content": text, "reasoning": "This must stay separate."}
    ]})
    reply = job["messages"][0]
    assert reply["content"] == text
    assert reply["reasoning"] == "This must stay separate."
    assert "<think>" in reply["sentences"][0]["text"]
    assert all("separate" not in s["text"] for s in reply["sentences"])


def test_template_escaping_after_last_sentence_preserves_spans():
    class EscapingTokenizer:
        chat_template = "escape"

        def apply_chat_template(self, messages, **kwargs):
            return self.encode(messages[-1]["content"].replace("<|", "< |"))

        def encode(self, text, **kwargs):
            return list(map(ord, text))

        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    tokenizer = EscapingTokenizer()
    reply = "The rain stopped. I stepped outside."
    record = {"id": "escaped", "messages": [{"role": "assistant", "content": reply + "\n<|end|>"}]}
    result = resolve_record_spans(record, tokenizer)
    assert [tokenizer.decode(result.input_ids[a:b]) for a, b in result.exact_spans] == [
        "The rain stopped.", "I stepped outside."
    ]


def test_transformers_v5_batch_encoding_and_strict_template_failure():
    class _FakeBatchEncoding(UserDict):
        pass

    class _BatchEncodingTok:
        chat_template = "mock-template"
        unk_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=True):
            ids = [2]
            for m in messages:
                ids.append(3 if m["role"] == "user" else 4)
                if m.get("reasoning"):
                    ids.extend([5, 6, 7])
                ids.extend(10 + (ord(ch) % 50) for ch in m["content"])
                ids.append(8)
            return _FakeBatchEncoding({"input_ids": ids}) if return_dict else ids

    msgs = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "World", "reasoning": "plan"}]
    ids = render_chat_tokens(_BatchEncodingTok(), msgs)
    assert ids[0] == 2 and 5 in ids

    class _BrokenTok(_BatchEncodingTok):
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("bad template variable")

    with pytest.raises(RuntimeError, match="apply_chat_template failed"):
        render_chat_tokens(_BrokenTok(), msgs)


@pytest.mark.skipif(
    GEMMA4_DIR is None or not (GEMMA4_DIR / "tokenizer.json").is_file(),
    reason="Set SLOPSCOPE_TEST_GEMMA4_DIR to a local Gemma-4 tokenizer dir to run live tokenizer tests",
)
def test_gemma4_tokenizer_reasoning_nonthinking_parity_and_fast_offsets():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(GEMMA4_DIR))
    assert "<turn|>" in special_tokens(tok)
    assert "</em>" not in special_tokens(tok)

    # The reasoning repeats the answer. Alignment must use its visible occurrence.
    think_msgs = [
        {"role": "user", "content": "Describe the rain outside."},
        {
            "role": "assistant",
            "reasoning": "The rain came at last. She waited by the door.",
            "content": "The rain came at last. She waited by the door.",
        },
    ]
    res_think = resolve_record_spans({"id": "think", "messages": think_msgs}, tok, min_words=3, skip_first_token=True)
    assert [s["text"] for s in res_think.sentences] == ["The rain came at last.", "She waited by the door."]
    assert res_think.meas_spans[0][0] == res_think.exact_spans[0][0] + 1
    assert res_think.meas_spans[1] == res_think.exact_spans[1]
    pre_tok = tok.decode([res_think.input_ids[res_think.exact_spans[0][0] - 1]], skip_special_tokens=False)
    assert "channel" in pre_tok or pre_tok.strip() == ""

    # 2. Non-thinking generation prompt parity + short opener ("No.") pre-filter token-#0 rule
    user_msg = [{"role": "user", "content": "Describe the weather."}]
    answer = "No. The rain came at last. She waited by the door."
    prompt_ids = tok.apply_chat_template(
        user_msg, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
    )
    comp_ids = tok.encode(answer, add_special_tokens=False)
    res_txt = resolve_record_spans(
        {"id": "weather", "messages": [*user_msg, {"role": "assistant", "content": answer}]}, tok
    )
    assert res_txt.input_ids == prompt_ids + comp_ids
    assert len(res_txt.meas_spans) == 2
    assert res_txt.meas_spans[0] == res_txt.exact_spans[0]

    literal = {"role": "assistant", "content": "Write a literal <think> in this example."}
    result = resolve_record_spans({"id": "literal", "messages": [*user_msg, literal]}, tok)
    assert result.sentences[0]["text"] == literal["content"]


def test_compilation_progress_counts_chats_across_files(tmp_path, capsys):
    paths = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    for path in paths:
        row = {"id": path.stem, "messages": [{"role": "assistant", "content": "A short reply."}]}
        path.write_text("\n" + json.dumps(row) + "\n   \n", encoding="utf-8")
    compile_corpus_jsonl(iter(paths), tmp_path / "compiled")
    output = capsys.readouterr().err
    assert "2/2 chats" in output and " chats/s" in output and "ETA 00:00" in output


def test_resume_reuses_compiled_jobs_in_input_order(tmp_path, monkeypatch, capsys):
    from slopscope.capture import corpus

    path = tmp_path / "input.jsonl"
    out = tmp_path / "compiled"
    records = [
        {"id": key, "messages": [{"role": "assistant", "content": f"Answer for chat {key}."}]}
        for key in ("a", "b", "c")
    ]

    def compile_rows(rows, **opts):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return compile_corpus_jsonl([path], out, **opts)

    original = compile_rows(records[:2])
    compiled = Path(original["jobs_path"])
    inode = compiled.stat().st_ino
    capsys.readouterr()
    normalized = []

    def track(row, **opts):
        normalized.append(row["id"])
        return normalize_record(row, **opts)

    monkeypatch.setattr(corpus, "normalize_record", track)
    warm = compile_rows(records[:2])
    assert not normalized and warm["records_reused"] == 2
    assert compiled.stat().st_ino == inode
    assert "Compiling" not in capsys.readouterr().err
    stats = compile_rows(records[::-1])
    assert normalized == ["c"] and stats["records_reused"] == 2
    assert "1/1 chats" in capsys.readouterr().err
    assert [json.loads(line)["job_id"] for line in compiled.read_text().splitlines()] == ["c", "b", "a"]
    assert stats["jobs_written"] == stats["target_sentences"] == 3

    normalized.clear()
    records[1]["messages"][0]["content"] = "A newly edited reply."
    compile_rows(records)
    assert normalized == ["b"]
    assert "A newly edited reply." in compiled.read_text()
    assert compile_rows(records, min_words=5)["records_skipped"] == 3
    assert compiled.read_text() == ""


def test_resume_partial_compilation_keeps_last_good_file(tmp_path, monkeypatch):
    from slopscope.capture import corpus

    path = tmp_path / "input.jsonl"
    out = tmp_path / "compiled"
    rows = [
        json.dumps({"id": k, "messages": [{"role": "assistant", "content": f"Chat number {k}."}]})
        for k in ("first", "second", "third")
    ]
    path.write_text(rows[0])
    compiled = Path(compile_corpus_jsonl([path], out)["jobs_path"])
    path.write_text("\n".join(rows))

    def interrupt(row, **opts):
        if row["id"] == "third":
            raise KeyboardInterrupt
        return normalize_record(row, **opts)

    with monkeypatch.context() as m:
        m.setattr(corpus, "normalize_record", interrupt)
        with pytest.raises(KeyboardInterrupt):
            compile_corpus_jsonl([path], out)
    assert json.loads(compiled.read_text())["job_id"] == "first"
    partial = out / "compiled_jobs.partial.jsonl"
    with partial.open("ab") as f:
        f.write(b'{"job_id":"third","messages":[')
    stats = compile_corpus_jsonl([path], out)
    assert stats["records_reused"] == 2 and stats["jobs_written"] == 3
    assert not partial.exists()
    assert len(compiled.read_text().splitlines()) == 3


def test_chat_defaults_and_explicit_targets(tmp_path):
    msgs = [
        {"role": "user", "content": "Hi there."},
        {"role": "assistant", "content": "An earlier assistant turn."},
        {"role": "user", "content": "Continue please."},
        {"role": "assistant", "content": "The lantern flickered once. Rain tapped the glass."},
    ]
    raw_path = tmp_path / "raw.jsonl"
    rows = [
        {"id": "last", "messages": msgs},
        {"id": "first", "group": "g1", "source": "st", "messages": [
            msgs[0], {**msgs[1], "target": True, "model_id": "old"}, *msgs[2:]
        ]},
        {"id": "both", "messages": [
            msgs[0], {**msgs[1], "target": True}, msgs[2], {**msgs[3], "target": True}
        ]},
        {"id": "cutoff", "messages": [{"role": "assistant", "content": "<think>cutoff"}]},
    ]
    raw_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = compile_corpus_jsonl([raw_path], tmp_path / "compiled")
    assert stats["records_read"] == 4
    assert stats["jobs_written"] == 3
    assert stats["records_skipped"] == 1
    assert stats["target_sentences"] == 6
    jobs = [json.loads(line) for line in Path(stats["jobs_path"]).read_text().splitlines()]
    assert [(job["job_id"], job["group"]) for job in jobs] == [
        ("last", "last"), ("first", "g1"), ("both", "both")
    ]
    assert [[m["turn_idx"] for m in j["messages"] if m.get("sentences")] for j in jobs] == [[3], [1], [1, 3]]
    assert jobs[1]["messages"][1]["model_id"] == "old"
    assert jobs[1]["source"] == "st"


@pytest.mark.parametrize("extra", [
    {"answer_text": "Hidden answer."}, {"response": "Hidden answer."}, {"completion": "Hidden answer."},
    {"text": "Hidden answer."}, {"prompt": "Hi"}, {"doc_id": "a"}, {"job_id": "a"}, {"prompt_id": "a"},
    {"domain": "a"}, {"prompt_ids": [1], "completion_ids": [2]},
])
def test_one_input_schema_rejects_alternate_fields(tmp_path, extra):
    chat = {"id": "x", "messages": [{"role": "assistant", "content": "A valid answer."}]}
    path = tmp_path / "invalid.jsonl"
    path.write_text("\n" + json.dumps({**chat, **extra}) + "\n")
    with pytest.raises(ValueError, match="invalid.jsonl:2: .*unexpected field"):
        compile_corpus_jsonl([path], tmp_path / "compiled")
    with pytest.raises(ValueError, match="unexpected field"):
        normalize_record({**chat, **extra})


@pytest.mark.parametrize("message", [
    {"role": "assistant", "content": "Hi", "turn_meta": {"target": True}},
    {"role": "assistant", "content": "Hi", "target": "true"},
    {"role": "assistant", "content": "Hi", "target": False},
    {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
    {"role": "user", "content": "Hi", "target": True},
    {"role": "user", "content": "No reply."},
])
def test_bad_chat_messages_fail_before_capture(message):
    with pytest.raises(ValueError):
        normalize_record({"id": "x", "messages": [message]})


def test_ids_are_required_and_unique_across_files(tmp_path):
    chat = {"messages": [{"role": "assistant", "content": "A valid answer."}]}
    with pytest.raises(ValueError, match="id must"):
        normalize_record(chat)
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    for path in paths:
        path.write_text(json.dumps({"id": "same", **chat}))
    with pytest.raises(ValueError, match="b.jsonl:1: duplicate id"):
        list(read_chats(paths))


class _ToyBlock(nn.Module):
    def __init__(self, d: int = 16, multi_stream: int = 0):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d))
        self.multi_stream = multi_stream

    def forward(self, x: torch.Tensor):
        y = self.proj(x)
        return (y.unsqueeze(2).expand(-1, -1, self.multi_stream, -1),) if self.multi_stream > 0 else (y,)


class _LlamaLike(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=n_layers)
        self.model = nn.Module()
        self.model.embed = nn.Embedding(16, d)
        with torch.no_grad():
            self.model.embed.weight.zero_()
            for i in range(16):
                self.model.embed.weight[i, i % d] = 2.0
        self.model.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])


class _GemmaMultimodalLike(nn.Module):
    def __init__(self, n_layers: int = 6, d: int = 12):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=d), vision_config=SimpleNamespace(hidden_size=8))
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.layers = nn.ModuleList([_ToyBlock(8) for _ in range(8)])
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])


    def get_decoder(self):
        return self.model.language_model


class _GLM4DLike(nn.Module):
    def __init__(self, n_layers: int = 3, d: int = 8):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=d, model_type="glm5_next_text", hc_mult=4))
        self._dec = nn.Module()
        self._dec.layers = nn.ModuleList([_ToyBlock(d, multi_stream=4) for _ in range(n_layers)])

    def get_decoder(self):
        return self._dec


def test_text_decoder_discovery_and_pooling():
    for cls, exp_n, exp_path, exp_d in (
        (_LlamaLike, 4, "model.layers", 8),
        (_GemmaMultimodalLike, 6, "get_decoder().layers", 12),
        (_GLM4DLike, 3, "get_decoder().layers", 8),
    ):
        m = cls()
        layers, _owner, path = discover_decoder_layers(m)
        assert (len(layers), path, text_config(m).hidden_size) == (exp_n, exp_path, exp_d)

    assert resolve_layer_indices(32, [10, -1, 20]) == [10, 20, 31]

    m3 = _LlamaLike(n_layers=2, d=8)
    def forward(input_ids, **kwargs):
        return m3.model.layers[0](m3.model.embed(input_ids))
    m3.model.forward = forward
    reader = SentenceReader(m3, [0])
    means = reader.read([2, 3, 4, 5], [(2, 4)], lambda _layer, values: values)[0]
    assert means[0, 3].item() == 0
    assert means[0, 4].item() == 1

    m4 = _GLM4DLike(n_layers=2)
    x = torch.randn(1, 5, 8)
    def multistream(**kwargs):
        h = x
        for blk in m4.get_decoder().layers:
            h = blk(h)[0].mean(dim=2)
        return h
    m4.get_decoder().forward = multistream
    output = SentenceReader(m4, [0, 1]).read([1]*5, [(1, 3)], lambda _layer, values: values)
    torch.testing.assert_close(output[1], x[:, 1:3].mean(dim=1))


def test_missing_and_unsupported_layer_outputs_fail():
    model = _LlamaLike(n_layers=1)
    reader = SentenceReader(model, [0])
    model.model.forward = lambda **kwargs: None
    with pytest.raises(RuntimeError, match="No decoder output"):
        reader.read([1], [(0, 1)], lambda _, x: x)
    block = model.model.layers[0]
    block.forward = lambda x: {"unknown": x}
    model.model.forward = lambda **kwargs: block(kwargs["input_ids"])
    with pytest.raises(TypeError, match="Layer 0"):
        reader.read([1], [(0, 1)], lambda _, x: x)
    assert not block._forward_hooks


def test_capture_reports_oom_in_terminal(tmp_path, monkeypatch, capsys):
    model = _LlamaLike(n_layers=1)

    def fail(input_ids, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 10.21 GiB.")

    model.model.forward = fail
    tok = _DummyByteBPETokenizer([b"prompt ", b"One ", b"two ", b"three."])
    tok.encode = lambda text, **kwargs: [1, 2, 3]
    monkeypatch.setattr("slopscope.capture.extractor.load_model_and_tokenizer", lambda *a, **kw: (model, tok))
    corpus = tmp_path / "chat.jsonl"
    corpus.write_text('{"id":"long","messages":[{"role":"assistant","content":"One two three."}]}\n')
    with pytest.raises(RuntimeError, match="failed job"):
        main(["discover", "tiny", "--run", str(tmp_path / "run"), "--input", str(corpus)])
    output = capsys.readouterr()
    assert "long" in output.err and "10.21 GiB" in output.err
    assert "special_tokens" not in output.out


def test_discover_captures_means(tmp_path, monkeypatch, capsys):
    model = _LlamaLike(n_layers=1)

    def forward(input_ids, **kwargs):
        return model.model.layers[0](model.model.embed(input_ids))

    model.model.forward = forward
    tok = _DummyByteBPETokenizer([b"prompt ", b"One ", b"two ", b"three."])
    tok.encode = lambda text, **kwargs: [1, 2, 3]
    monkeypatch.setattr("slopscope.capture.extractor.load_model_and_tokenizer", lambda *a, **kw: (model, tok))
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(
        json.dumps({"id": str(i), "messages": [{"role": "assistant", "content": "One two three."}]}) + "\n"
        for i in range(2)
    ))
    run = tmp_path / "run"
    args = ["discover", "tiny", "--run", str(run), "--input", str(corpus), "--reference", str(corpus)]
    args.extend(["--stop-after", "capture"])
    tok.all_special_tokens = ["<end>"]
    main(args)
    for directory in (run / "activations", run / "reference_activations"):
        assert json.loads((directory / "manifest.json").read_text())["special_tokens"] == ["<end>"]
        shard = load_file(next((directory / "shards").glob("*.safetensors")))
        assert set(shard) == {"mean"}
        assert shard["mean"].shape == (2, 1, 8)

    def unexpected_work(*args, **kwargs):
        pytest.fail("A completed run should skip sentence splitting and model loading")

    capsys.readouterr()
    monkeypatch.setattr("slopscope.capture.corpus.normalize_record", unexpected_work)
    monkeypatch.setattr("slopscope.capture.extractor.load_model_and_tokenizer", unexpected_work)
    main(args)
    stderr = capsys.readouterr().err
    assert stderr.count("Reusing 2 compiled chats") == 2
    assert stderr.count("Resuming capture · 2/2 jobs saved · 0 remaining") == 2
    assert "Compiling" not in stderr and "Tokenizing" not in stderr


def test_windowing_and_worker_prefixed_shard_merge(tmp_path: Path):
    class _SpaceTok:
        chat_template = None

        def encode(self, text, add_special_tokens=True):
            return list(range(len(text.split())))

    msgs = [
        {"role": "user", "content": " ".join(["word"] * 300)},
        {"role": "assistant", "content": "Clear sentence here.", "sentences": split_sentences_with_spans("Clear sentence here.")},
    ]
    with pytest.raises(ValueError, match="exceeds max_tokens"):
        build_windows(msgs, _SpaceTok(), max_tokens=100, allow_lossy_windowing=False)

    # Worker-prefixed shard merge requires zero metadata rewriting and loads cleanly
    w0_dir = tmp_path / "w0"
    w1_dir = tmp_path / "w1"
    for wi, wdir in enumerate((w0_dir, w1_dir)):
        writer = ActivationShardWriter(wdir, layers=[10, 11], hidden_size=8, model_id="m1", shard_size=1, shard_prefix=f"b0000w{wi}")
        writer.add_job_results(
            {"job_id": f"j{wi}", "error": None},
            [torch.ones(1, 2, 8, dtype=torch.float16) * (wi + 1)],
            [{"job_id": f"j{wi}", "word_count": 4, "group": f"g{wi}", "text": f"Worker {wi} sentence here."}],
        )
        writer.flush()

    merged_dir = tmp_path / "merged"
    assert _merge_worker_outputs([w0_dir, w1_dir], merged_dir) == 2
    metas, plan = load_activation_metas([("target", merged_dir)], min_words=3)
    assert len(metas) == 2 and len(plan) == 2
    assert load_layers_from_shards(plan, layers=[10])[10].shape == (2, 8)
    assert all(set(load_file(path)) == {"mean"} for path, *_ in plan)

    with pytest.raises(ValueError, match="incompatible settings"):
        ActivationShardWriter(merged_dir, layers=[10, 12], hidden_size=8, model_id="m1")
