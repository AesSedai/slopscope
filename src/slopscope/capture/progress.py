"""Chat preparation and a single capture display shared by all workers."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from slopscope.progress import ProgressRows, meter


class CaptureProgress(ProgressRows):
    def __init__(self, jobs: int, prompts: int, resumed: dict[str, int], pending_tokens: int, log_dir: Path):
        super().__init__()
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self.jobs = jobs
        self.prompts = prompts
        self.resumed = len(resumed)
        self.previous_tokens = sum(resumed.values())
        self.total_tokens = self.previous_tokens + pending_tokens
        self.counts = Counter()
        self.layers = []
        self.started = None
        self.rate = 0.0
        self._draw()

    def _lines(self, now: float, width: int) -> list[str]:
        c = self.counts
        done = self.resumed + c["completed"]
        covered = self.previous_tokens + c["tokens"]
        elapsed = tqdm.format_interval(now - self.created)
        # Large jobs run first. Estimate remaining time from corpus coverage since
        # this invocation started processing, excluding resumed jobs and model load.
        eta = "?"
        if done + c["errors"] == self.jobs:
            eta = "00:00"
        elif self.started is not None and c["tokens"]:
            eta = tqdm.format_interval((now - self.started) * (self.total_tokens - covered) / c["tokens"])

        digits = len(f"{max(self.jobs, self.total_tokens):,}")

        def count(n, noun):
            return f"{n:,} {noun}" + ("" if n == 1 else "s")

        timing = f"{elapsed} elapsed  ·  ETA {eta}"
        workers = f"{c['inflight']} in flight  ·  {count(self.prompts, 'prompt')}"
        work = f"{c['processed_tokens']:,} processed  ·  {self.rate:,.0f} tk/s"
        health = f"{count(c['cache_fallbacks'], 'fallback')}  ·  {count(c['errors'], 'error')}"
        meters = [
            meter("Jobs", done, self.jobs, width, digits),
            meter("Tokens", covered, self.total_tokens, width, digits),
        ]
        if width < 80:
            return [
                f"Capture  {timing}",
                f"         {workers}",
                *meters,
                f"Model    {work}",
                f"         {health}",
            ]
        return [f"Capture  {timing}  ·  {workers}", *meters, f"Model    {work}  ·  {health}"]

    def update(self, event: dict) -> None:
        if "cache_fallback" in event:
            with (self.log_dir / "cache_fallbacks.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(event["cache_fallback"]) + "\n")
            event = {"cache_fallbacks": 1}
        if "message" in event:
            tqdm.write(event["message"], file=sys.stderr)
            return
        if "layers" in event:
            if not self.layers:
                self.layers = event["layers"]
                tqdm.write(event["loaded"], file=sys.stderr)
            elif self.layers != event["layers"]:
                raise ValueError("Capture workers selected different decoder layers")
            return
        if event.get("inflight", 0) > 0 and self.started is None:
            self.started = time.monotonic()
        c = self.counts
        c.update(event)
        elapsed = time.monotonic() - self.started if self.started is not None else 0
        self.rate = c["processed_tokens"] / elapsed if elapsed else 0
        changed = event.get("inflight") or event.get("cache_fallbacks") or event.get("errors")
        self._draw(force=self.interactive and bool(changed))
