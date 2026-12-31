"""Pluggable LLM judge clients for automated latent purity auditing.

Supports:
  1. Standard OpenAI-compatible `/v1/chat/completions` JSON mode (`OpenAIJudgeClient`)
  2. `/v1/systemone` decision-model endpoints (`SystemOneJudgeClient`)

All endpoints, models, and API keys are supplied via constructor args, CLI flags, or environment
variables (`SLOPSCOPE_JUDGE_URL`, `SLOPSCOPE_JUDGE_MODEL`, `SLOPSCOPE_JUDGE_API_KEY`, `OPENAI_API_KEY`).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import requests


def _question_text(spec: str | Mapping[str, Any]) -> str:
    return str(spec["instructions"]) if isinstance(spec, Mapping) else str(spec)


class JudgeClient(ABC):
    """Abstract base interface for scoring protocol-agnostic rubric questions (`{key: instructions}`)."""

    @abstractmethod
    def score(self, state: str, questions: Mapping[str, Any]) -> dict[str, float]:
        """Return a score from 0 to 1 for each question."""


def _parse_json_scores(raw_text: str, keys: list[str]) -> dict[str, float]:
    """Extract `{key: float_in_0_1}` from an LLM JSON response."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
    start, end = txt.find("{"), txt.rfind("}")
    if start >= 0 and end > start:
        txt = txt[start : end + 1]
    obj = json.loads(txt)
    out: dict[str, float] = {}
    for k in keys:
        val = obj.get(k, 0.0)
        if isinstance(val, bool):
            fval = 1.0 if val else 0.0
        elif isinstance(val, (int, float)):
            fval = float(val)
        elif isinstance(val, str):
            low = val.strip().lower()
            fval = 1.0 if low in ("yes", "true", "1") else (0.0 if low in ("no", "false", "0") else float(low))
        else:
            fval = 0.0
        out[k] = round(min(1.0, max(0.0, fval)), 4)
    return out


class _HTTPJudgeClient(JudgeClient):
    """Shared HTTP configuration, thread-local session pooling, and retry logic."""

    def __init__(
        self,
        endpoint_suffix: str,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 6,
    ):
        url = (base_url or os.environ.get("SLOPSCOPE_JUDGE_URL") or "").strip().rstrip("/")
        if not url:
            raise ValueError("Judge base_url is required. Pass --judge-url or set SLOPSCOPE_JUDGE_URL.")
        self.endpoint = url if url.endswith(endpoint_suffix) else url.removesuffix("/v1") + endpoint_suffix
        self.model = (model or os.environ.get("SLOPSCOPE_JUDGE_MODEL") or "").strip()
        if not self.model:
            raise ValueError("Judge model is required. Pass --judge-model or set SLOPSCOPE_JUDGE_MODEL.")
        self.api_key = (
            api_key or os.environ.get("SLOPSCOPE_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        ).strip()
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        s = getattr(self._tls, "s", None)
        if s is None:
            s = requests.Session()
            if self.api_key:
                s.headers["Authorization"] = f"Bearer {self.api_key}"
            self._tls.s = s
        return s

    def _post_json(self, body: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session().post(self.endpoint, json=body, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"{type(self).__name__} failed after {self.max_retries} attempts: {last_err}")


class OpenAIJudgeClient(_HTTPJudgeClient):
    """Judge client using any OpenAI-compatible `/v1/chat/completions` endpoint in JSON mode."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 120.0,
        max_retries: int = 6,
    ):
        super().__init__(
            "/v1/chat/completions",
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    def score(self, state: str, questions: Mapping[str, Any]) -> dict[str, float]:
        keys = list(questions.keys())
        rubric = [
            (
                "Evaluate the SAE latent report below and return ONLY a single JSON object mapping each key "
                "to your estimate in [0.0, 1.0] (0.0 = definitely NO, 1.0 = definitely YES)."
            ),
            "",
            "Rubric keys:",
            *(f'- "{k}": {_question_text(spec)}' for k, spec in questions.items()),
        ]
        payload = self._post_json(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "\n".join(rubric)},
                    {"role": "user", "content": state},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
            }
        )
        content = str(payload["choices"][0]["message"].get("content") or "")
        return _parse_json_scores(content, keys)


class SystemOneJudgeClient(_HTTPJudgeClient):
    """Judge client for `/v1/systemone` decision-model servers."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float = 120.0,
        max_retries: int = 8,
    ):
        super().__init__(
            "/v1/systemone",
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    def score(self, state: str, questions: Mapping[str, Any]) -> dict[str, float]:
        wrapped = {k: {"type": "noul", "instructions": _question_text(v)} for k, v in questions.items()}
        payload = self._post_json({"model": self.model, "state": state, "questions": wrapped})
        return {key: round(float(payload["answers"][key]["noul"]), 4) for key in questions}


def create_judge_client(
    protocol: str = "openai",
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> JudgeClient:
    """Instantiate a configured `JudgeClient` (`openai` or `systemone`)."""
    proto = protocol.strip().lower()
    if proto == "openai":
        return OpenAIJudgeClient(base_url=base_url, model=model, api_key=api_key, timeout=timeout)
    if proto == "systemone":
        return SystemOneJudgeClient(base_url=base_url, model=model, api_key=api_key, timeout=timeout)
    raise ValueError(f"Unsupported judge protocol {protocol!r}; expected 'openai' or 'systemone'")
