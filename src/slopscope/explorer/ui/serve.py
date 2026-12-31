"""Local HTTP server for the SlopScope Trope Explorer (standard library only).

  python3 serve.py [--host 127.0.0.1] [--port 8777]

Serves static Explorer assets plus instant search, example-fetch and review endpoints:
  - GET /api/search?q=...[&re=1]
  - GET /api/latents?rows=1,2
  - GET /api/layer?layer=24
  - GET /api/review            the saved decisions in review.json
  - PUT /api/review            save every decision (JSON body), written atomically
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from array import array
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

try:  # the package is absent when serve.py runs on its own from a copied site
    from slopscope.audit.calibration import check_review
except ImportError:  # pragma: no cover
    check_review = None

ROOT = Path(__file__).resolve().parent
SLOTS = 16
STRAIGHT = str.maketrans("\u2018\u2019\u201c\u201d\u00a0", "''\"\" ")


def fold(s: str) -> str:
    return s.translate(STRAIGHT).lower()


class Index:
    def __init__(self, path: Path) -> None:
        d = json.loads(path.read_text(encoding="utf-8"))
        self.n = int(d["n"])
        self.layer_start = {int(k): int(v) for k, v in d["layer_start"].items()}
        self.ptr = array("q", d["ptr"])
        self.act = array("d", d["act"])
        self.text = array("i", d["text"])
        self.group = array("i", d["group"])
        self.tag = array("i", d["tag"])
        self.turn = array("i", d["turn"])
        self.dlg = array("i", d["dlg"])
        self.texts = d["texts"]
        self.groups = d["groups"]
        self.fields = [
            ([fold(s) for s in d[strings]], array("q", d[post]["ptr"]), array("i", d[post]["slots"]))
            for strings, post in (("texts", "text_postings"), ("groups", "group_postings"))
        ]

    def examples(self, row: int) -> list[list]:
        return [
            [self.act[s], self.texts[self.text[s]], self.groups[self.group[s]], self.tag[s], self.turn[s], self.dlg[s]]
            for s in range(self.ptr[row], self.ptr[row + 1])
        ]

    def layer_rows(self, layer: int) -> range:
        a = self.layer_start[layer]
        return range(a, min((v for v in self.layer_start.values() if v > a), default=self.n))

    def search(self, q: str, regex: bool) -> dict[int, int]:
        if regex:
            q = q.translate(STRAIGHT)
            hit = re.compile(q, 0 if q == q.lower() else re.IGNORECASE).search
        else:
            needle = " ".join(fold(q).split())

            def hit(s: str) -> bool:
                return needle in s
        masks: dict[int, int] = {}
        for strings, ptr, slots in self.fields:
            for v, s in enumerate(strings):
                if hit(s):
                    for code in slots[ptr[v] : ptr[v + 1]]:
                        row, pos = divmod(code, SLOTS)
                        masks[row] = masks.get(row, 0) | (1 << pos)
        return masks


class ReviewFile:
    """review.json in the run directory: read on request, written whole and atomically on every decision."""

    MAX_BYTES = 32 << 20

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.set_aside: Path | None = None

    def read(self) -> dict:
        if self.path is None:
            return {"review": None, "readonly": True}
        out = {"review": None, "readonly": False, "path": str(self.path), "run": str(self.path.parent)}
        if not self.path.is_file():
            return out
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if check_review is not None:
                check_review(raw, self.path.name)
            out["review"] = raw
        except (ValueError, OSError) as e:
            out["problem"] = str(e)
        return out

    def write(self, raw: dict) -> dict:
        if check_review is None:
            raise ValueError("Saving needs the slopscope package. Start Explorer with `slopscope review`.")
        kept, dropped = check_review(raw, "the saved review")
        assert self.path is not None
        if self.path.is_file() and self.set_aside is None and "problem" in self.read():
            # Never overwrite a file the owner may still want: keep the unreadable one beside the new one.
            self.set_aside = self.path.with_name(f"{self.path.stem}.unreadable-{time.strftime('%Y%m%d-%H%M%S')}.json")
            self.path.rename(self.set_aside)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)
        return {"saved": True, "kept": len(kept), "dropped": len(dropped),
                "set_aside": str(self.set_aside) if self.set_aside else None}


def make_explorer_http_server(
    site_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8777,
    review_out: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` serving an Explorer site (works over SSH tunnels).

    With `review_out`, decisions made in the page are saved to that file; without it the page is read-only.
    """
    site_root = Path(site_dir).resolve()
    index = Index(site_root / "index" / "mean.json")
    review = ReviewFile(Path(review_out).resolve() if review_out else None)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, directory=str(site_root), **kwargs)

        def log_message(self, *args) -> None:
            return

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def reply(self, payload, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/api/"):
                self.api()
            else:
                super().do_GET()

        def do_PUT(self) -> None:
            if urlsplit(self.path).path != "/api/review":
                return self.reply({"error": "Unknown endpoint."}, 404)
            # Only this page may write: a cross-site form can't send JSON without a preflight this server never
            # answers, and a browser always names the page's origin, which must be the host it was served from.
            origin = self.headers.get("Origin")
            if self.headers.get_content_type() != "application/json" or (
                origin is not None and urlsplit(origin).netloc != self.headers.get("Host")
            ):
                return self.reply({"error": "refused"}, 403)
            if review.path is None:
                return self.reply({"error": "readonly"}, 409)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= ReviewFile.MAX_BYTES:
                    raise ValueError("The review is empty or too large.")
                self.reply(review.write(json.loads(self.rfile.read(n))))
            except ValueError as e:
                self.reply({"error": "invalid", "detail": str(e)}, 400)
            except OSError as e:
                self.reply({"error": "write", "detail": f"Couldn't write {review.path}: {e.strerror}"}, 500)

        def api(self) -> None:
            url = urlsplit(self.path)
            args = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/search":
                    t0 = time.perf_counter()
                    masks = index.search(args["q"], args.get("re") == "1")
                    rows = sorted(masks)
                    self.reply(
                        {
                            "rows": rows,
                            "masks": [masks[r] for r in rows],
                            "ms": round(1000 * (time.perf_counter() - t0), 1),
                        }
                    )
                elif url.path == "/api/latents":
                    rows = [int(r) for r in args["rows"].split(",")]
                    if not all(0 <= r < index.n for r in rows):
                        raise KeyError("rows")
                    self.reply({"rows": rows, "examples": [index.examples(r) for r in rows]})
                elif url.path == "/api/review":
                    self.reply(review.read())
                elif url.path == "/api/layer":
                    rows = index.layer_rows(int(args["layer"]))
                    self.reply({"rows": list(rows), "examples": [index.examples(r) for r in rows]})
                else:
                    self.reply({"error": "Unknown endpoint."}, 404)
            except re.error as e:
                self.reply({"error": "pattern", "detail": str(e)})
            except (KeyError, ValueError) as e:
                self.reply({"error": f"Missing or invalid parameter: {e}"}, 400)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def serve_explorer(
    site_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8777,
    review_out: Path | None = None,
) -> None:
    """Serve a built SlopScope Explorer directory over HTTP."""
    t0 = time.time()
    try:
        server = make_explorer_http_server(site_dir, host=host, port=port, review_out=review_out)
    except OSError as e:
        sys.exit(f"Port {port} is unavailable ({e.strerror}).")

    print(f"SlopScope Explorer ready in {time.time() - t0:.1f}s -> http://{host}:{port}/", flush=True)
    if review_out is not None:
        print(f"Every Keep and Drop is saved to {review_out}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--review-out", default=None)
    args = ap.parse_args()
    serve_explorer(ROOT, host=args.host, port=args.port, review_out=Path(args.review_out) if args.review_out else None)


if __name__ == "__main__":
    main()
