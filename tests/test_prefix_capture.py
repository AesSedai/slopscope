"""Prefix sharing, duplicate identities, worker assignment, and live capture counters."""

import json
import multiprocessing
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from slopscope.capture.corpus import normalize_record
from slopscope.capture.extractor import _worker, extract_activations
from slopscope.capture.plan import plan_capture, schedule
from slopscope.capture.progress import CaptureProgress
from slopscope.models import SentenceReader
from slopscope.workers import _run_worker


class CharTokenizer:
    chat_template = "test"

    def apply_chat_template(self, messages, **kwargs):
        return list(map(ord, "".join(m["content"] for m in messages)))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class CausalModel(nn.Module):
    """A mutable cache and cumulative states expose both branch contamination and offset errors."""

    def __init__(self, fail=False):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1, num_hidden_layers=1)
        self.layers = nn.ModuleList([nn.Identity()])
        self.calls = []
        self.fail = fail

    def forward(self, input_ids, attention_mask, use_cache, cache=None):
        seq = input_ids[0].tolist()
        previous = [] if cache is None else cache
        self.calls.append((len(previous), len(seq), use_cache))
        if cache is not None and self.fail:
            raise torch.OutOfMemoryError("test cache too big")
        previous.extend(seq)
        assert attention_mask.shape == (1, len(previous))
        running = torch.tensor(previous).float().cumsum(0)
        self.layers[0](running[-len(seq) :].view(1, -1, 1))
        return SimpleNamespace(cache=previous if use_cache else None)


def job(key, prompt, reply):
    return normalize_record(
        {
            "id": key,
            "group": "group-" + key,
            "source": "source-" + key,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "model_id": "writer-" + key, "content": reply},
            ],
        }
    )


def run_capture(root, monkeypatch, model, jobs):
    monkeypatch.setattr(
        "slopscope.capture.extractor.load_model_and_tokenizer", lambda *a, **k: (model, CharTokenizer())
    )
    path = root / "compiled.jsonl"
    path.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    return extract_activations(model_id="tiny", jobs_path=path, out_dir=root, shard_size=1)


@pytest.mark.parametrize("fail", [False, True])
def test_reuse_preserves_rows_and_resume(tmp_path, monkeypatch, capsys, fail):
    prompt = "Shared prompt."
    a, b = "One two three.", "Four five six."
    jobs = [job("a", prompt, a), job("b", prompt, b), job("c", prompt, a)]
    model = CausalModel(fail)
    stats = run_capture(tmp_path, monkeypatch, model, jobs)
    n = len(prompt)
    assert stats["tokens"] == stats["total_tokens"] == 3 * n + 2 * len(a) + len(b)
    assert stats["processed_tokens"] == n + len(a) + len(b) + (2 * n if fail else 0)
    assert stats["duplicates"] == 1 and stats["completed"] == 3
    assert stats["cached_prompts"] == (0 if fail else 1)
    assert stats["sentences"] == 3 and not stats["errors"]
    if not fail:
        assert model.calls == [(0, n, True), (n, len(a), True), (n, len(b), True)]
    else:
        assert model.calls[-2:] == [(0, n + len(a), False), (0, n + len(b), False)]
    rows = [json.loads(line) for line in (tmp_path / "sentences_meta.jsonl").read_text().splitlines()]
    assert {r["job_id"] for r in rows} == {"a", "b", "c"}
    for row in rows:
        key = row["job_id"]
        assert (row["group"], row["source"], row["model_id"]) == (
            "group-" + key,
            "source-" + key,
            "writer-" + key,
        )
        assert row["tok_start"] == n + 1 and row["exact_tok_start"] == n
        shard = load_file(tmp_path / "shards" / f"shard_{row['shard_id']:05d}.safetensors")
        expected = torch.tensor(list(map(ord, prompt + row["text"]))).float().cumsum(0)[n + 1 :].mean().half()
        assert shard["mean"][row["row_idx"], 0, 0] == expected
    output = capsys.readouterr().err
    assert stats["cache_fallbacks"] == int(fail)
    assert "test cache too big" not in output
    if fail:
        assert "1 fallback  ·  0 errors" in output
        log = json.loads((tmp_path / "logs/cache_fallbacks.jsonl").read_text())
        assert log["job_id"] == "a" and log["stage"] == "reply" and "test cache too big" in log["error"]
    assert "2/2 chats" in output and " chats/s" in output
    for label in ("3 / 3", "0 in flight", "1 prompt", "Tokens", "processed", "tk/s", "0 errors"):
        assert label in output
    model.calls.clear()
    retry = run_capture(tmp_path, monkeypatch, model, jobs + [job("d", prompt, b)])
    assert retry["todo"] == 1 and retry["processed_tokens"] == n + len(b)
    assert model.calls == [(0, n + len(b), False)]
    assert "4 / 4" in capsys.readouterr().err
    finished = run_capture(tmp_path, monkeypatch, model, jobs)
    assert finished["todo"] == 0 and finished["total_tokens"] == stats["tokens"]
    assert finished["completed"] == finished["resumed"] == finished["sentences"] == 3
    assert finished["tokens"] == finished["total_tokens"] and finished["processed_tokens"] == 0


def test_plan_verifies_tokens_and_keeps_groups_together():
    class VariantTemplate(CharTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            ids = super().apply_chat_template(messages)
            if messages[-1]["content"].startswith("B"):
                ids[2] += 1
            return ids

    jobs = [
        job("a", "Hello", "A long reply."),
        job("b", "Hello", "B long reply."),
        job("c", "Hi", "C long reply."),
        job("d", "Bye", "D long reply."),
    ]
    plan, count = plan_capture(jobs, {}, VariantTemplate(), max_tokens=100, allow_lossy_windowing=False)
    assert count == 3 and plan[0].prefix == list(map(ord, "He"))
    buckets = schedule(plan, 2)
    assert buckets[0] == [plan[0]] and buckets[1] == [plan[2], plan[1]]
    assert [len(x.entries) for x in buckets[0]] == [2]


def test_targets_are_part_of_identity():
    msgs = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "A first answer."},
        {"role": "user", "content": "Follow up."},
        {"role": "assistant", "content": "Another useful answer."},
    ]
    jobs = [
        normalize_record(
            {"id": str(i), "messages": [{**m, "target": True} if j == i else m for j, m in enumerate(msgs)]}
        )
        for i in [1, 3]
    ]
    groups, _ = plan_capture(jobs, {}, CharTokenizer(), max_tokens=100, allow_lossy_windowing=False)
    assert len(groups) == 2
    assert not any(g.prefix for g in groups)


def test_progress_combines_worker_events_and_errors(capsys, tmp_path):
    p = CaptureProgress(jobs=3, prompts=2, resumed={"old": 10}, pending_tokens=90, log_dir=tmp_path)
    p.update({"inflight": 1})
    p.update({"inflight": 1})
    assert "2 in flight" in p._lines(p.created, 80)[0]
    p.update({"inflight": -1, "completed": 1, "tokens": 50, "processed_tokens": 45})
    p.update({"inflight": -1, "errors": 1})
    p.close()
    output = capsys.readouterr().err
    assert "2 / 3" in output and "1 error" in output
    assert "60 / 100" in output and "45 processed" in output
    assert "\x1b" not in output and "\r" not in output


def test_capture_progress_separates_jobs_coverage_and_forward_work(tmp_path, monkeypatch):
    p = CaptureProgress(
        jobs=3892,
        prompts=1855,
        resumed={"old": 10_000_000},
        pending_tokens=7_242_561,
        log_dir=tmp_path,
    )
    p.update({"inflight": 8})
    monkeypatch.setattr("slopscope.capture.progress.time.monotonic", lambda: p.started + 100)
    p.update({"completed": 1435, "tokens": 3_412_392, "processed_tokens": 2_000_000})
    for width in (60, 80, 120):
        lines = p._lines(p.started + 100, width)
        assert all(len(line) < width for line in lines)
        assert "ETA 01:52" in lines[0]
        jobs, tokens = [line for line in lines if "%" in line]
        assert jobs.startswith("Jobs") and "37%" in jobs and "1,436 / 3,892" in jobs
        assert tokens.startswith("Tokens") and "78%" in tokens and "13,412,392 / 17,242,561" in tokens
        assert jobs.index("/") == tokens.index("/")
        assert "2,000,000 processed" in "\n".join(lines)
        assert "20,000 tk/s" in "\n".join(lines)
    p.close()


def _noisy_worker(path, events):
    def load(*args, **kwargs):
        os.write(2, b"native allocator warning\n")
        print("model warning", file=sys.stderr)
        return CausalModel(), CharTokenizer()

    opts = {"model_id": "tiny", "layers": None, "skip_first_token": True, "shard_size": 1}
    with patch("slopscope.capture.extractor.load_model_and_tokenizer", load):
        _run_worker(_worker, 3, ([], path, {}, opts), path, events)


def test_worker_stderr_does_not_interleave_with_parent_bar(tmp_path, capfd):
    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_noisy_worker, args=(tmp_path, send))
    worker.start()
    send.close()
    worker.join(timeout=30)
    if worker.is_alive():
        worker.terminate()
        worker.join()
    assert worker.exitcode == 0
    assert "layers" in recv.recv()
    recv.close()
    log = (tmp_path / "gpu_3.log").read_text()
    assert "native allocator warning" in log and "model warning" in log
    stderr = capfd.readouterr().err
    assert "native allocator warning" not in stderr and "model warning" not in stderr


def test_decoder_uses_its_own_cache_argument_and_guards_spans():
    class LegacyModel(CausalModel):
        def forward(self, input_ids, attention_mask, use_cache, past_key_values=None):
            out = super().forward(input_ids, attention_mask, use_cache, cache=past_key_values)
            return SimpleNamespace(past_key_values=out.cache)

    model = LegacyModel()
    reader = SentenceReader(model)
    prefix = reader.prefill([1, 2])
    result = reader.read([1, 2, 3], [(2, 3)], lambda _, x: x, prefix=prefix)
    assert result[0].item() == 6
    assert model.calls == [(0, 2, True), (2, 1, True)]
    for ids, start in [([1, 4, 3], 2), ([1, 2, 3], 1)]:
        with pytest.raises(ValueError, match="Cached prefix"):
            reader.read(ids, [(start, 3)], lambda _, x: x, prefix=prefix)


def test_decoder_without_cache_falls_back_once_per_worker(tmp_path, monkeypatch):
    class NoCache(CausalModel):
        def forward(self, *args, **kwargs):
            super().forward(*args, **kwargs)
            return SimpleNamespace()

    model = NoCache()
    jobs = [
        job(p + r, p, r) for p in ["Hello", "World"] for r in ["A short answer.", "Some different words."]
    ]
    stats = run_capture(tmp_path, monkeypatch, model, jobs)
    assert stats["completed"] == 4 and stats["errors"] == stats["cached_prompts"] == 0
    assert stats["processed_tokens"] == stats["total_tokens"] + len("Hello")
    assert sum(use_cache for _, _, use_cache in model.calls) == 1


def test_interrupted_worker_resume_skips_only_published_jobs(tmp_path, monkeypatch):
    from slopscope.capture.extractor import ActivationShardWriter
    from slopscope.sae.train import load_activation_metas

    jobs = [job("a", "Hello", "One two three."), job("b", "Hello", "Four five six.")]
    worker = tmp_path / ".slopscope_workers_crash/gpu_4"
    writer = ActivationShardWriter(
        worker, layers=[0], hidden_size=1, model_id="tiny", shard_size=1, shard_prefix="b0000w0"
    )
    for j in jobs:
        writer.add_job_results(
            {"job_id": j["job_id"], "n_sents": 1, "tokens": 19},
            [torch.ones(1, 1, 1, dtype=torch.float16)],
            [{"job_id": j["job_id"], "word_count": 3, "sent_idx": 0, "turn_idx": 1}],
        )
    # Ctrl+C after writing metadata for b but before its completion record landed.
    writer.done_path.write_bytes(writer.done_path.read_bytes().splitlines()[0] + b'\n{"job_id":')
    with writer.meta_path.open("ab") as f:
        f.write(b'{"job_id":')
    model = CausalModel()
    stats = run_capture(tmp_path, monkeypatch, model, jobs)
    assert stats["resumed"] == stats["todo"] == len(model.calls) == 1
    assert stats["sentences"] == stats["completed"] == 2
    assert {m["job_id"] for m in load_activation_metas([("target", tmp_path)])[0]} == {"a", "b"}
    assert len((tmp_path / "sentences_meta.jsonl").read_text().splitlines()) == 2
    assert run_capture(tmp_path, monkeypatch, model, jobs)["resumed"] == 2
    assert len(model.calls) == 1
