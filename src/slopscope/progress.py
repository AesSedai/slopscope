"""Shared terminal progress displays."""

from __future__ import annotations

import os
import shutil
import sys
import time

from tqdm import tqdm


def chat_progress(desc: str, total: int | None, iterable=None) -> tqdm:
    layout = "{l_bar}{bar:10}| {n:,}/{total:,} chats [{elapsed}, ETA {remaining}, {rate_noinv_fmt}]"
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        disable=total == 0,
        unit=" chats",
        bar_format=layout if total else None,
    )


def meter(label: str, count: int, total: int, width: int, digits: int | None = None) -> str:
    digits = digits or len(f"{total:,}")
    bar_width = min(22, width - 21 - 2 * digits)
    bar = f" |{{bar:{bar_width}}}|" if bar_width >= 6 else ""
    return tqdm.format_meter(
        count,
        total,
        0,
        prefix=label,
        bar_format="{desc:<9}{percentage:3.0f}%" + bar + f" {{n:>{digits},}} / {{total:,}}",
    )


class ProgressRows:
    """Update a fixed set of terminal rows, or print periodic snapshots in logs."""

    def __init__(self):
        self.created = time.monotonic()
        self.interactive = sys.stderr.isatty() and os.environ.get("TERM") != "dumb"
        self.width = shutil.get_terminal_size().columns if self.interactive else 80
        self.rows = []
        self.last_draw = None

    def _lines(self, now: float, width: int) -> list[str]:
        raise NotImplementedError

    def _draw(self, *, force=False):
        now = time.monotonic()
        interval = 0.2 if self.interactive else 15
        if not force and self.last_draw is not None and now - self.last_draw < interval:
            return
        self.last_draw = now
        lines = self._lines(now, self.width)
        if not self.interactive:
            print("\n".join(lines), file=sys.stderr, flush=True)
        elif not self.rows:
            self.rows = [
                tqdm(position=i, desc=line, bar_format="{desc}", dynamic_ncols=True)
                for i, line in enumerate(lines)
            ]
        else:
            for row, line in zip(self.rows, lines):
                row.set_description_str(line)

    def close(self):
        self._draw(force=True)
        for row in self.rows:
            row.close()
