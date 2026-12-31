"""Resident HTTP Frozen-Bank Top-K SAE Scoring Server (`GET /health`, `POST /score_batch`)."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .scorer import FrozenBankScorer


def make_scorer_http_server(
    scorer: FrozenBankScorer,
    *,
    host: str = "127.0.0.1",
    port: int = 10592,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` bound to `(host, port)`."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_id": scorer.model_id,
                        "layer_path": scorer.layer_path,
                        "n_layers": len(scorer.hook_layers),
                        "n_dirs": scorer.bank.n_dirs,
                        "n_excluded": len(scorer.exclude_latents),
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/score_batch":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(req, dict) or set(req) != {"items"} or not isinstance(req["items"], list):
                    self._send_json(400, {"error": "Request body must be a JSON object with an 'items' list."})
                    return
                t0 = time.monotonic()
                scores = scorer.score_batch(req["items"])
                self._send_json(200, {"scores": scores, "elapsed_s": round(time.monotonic() - t0, 3)})
            except (ValueError, KeyError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def serve_frozen_scorer(
    *,
    model_id: str | None,
    bank_path: Path,
    host: str = "127.0.0.1",
    port: int = 10592,
    dtype: str = "bfloat16",
    device_map: str | dict[str, Any] = "auto",
    trust_remote_code: bool = False,
    exclude_latents: set[tuple[int, int]] | None = None,
    min_words: int | None = None,
    skip_first_token: bool | None = None,
    z_cap: float = 3.0,
) -> None:
    scorer = FrozenBankScorer(
        model_id,
        bank_path,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        exclude_latents=exclude_latents,
        min_words=min_words,
        skip_first_token=skip_first_token,
        z_cap=z_cap,
    )
    srv = make_scorer_http_server(scorer, host=host, port=port)
    print(
        f"[slopscope/score --serve] Listening on http://{host}:{port} | model={scorer.model_id} | "
        f"dirs={scorer.bank.n_dirs} (excluded={len(scorer.exclude_latents)})",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
