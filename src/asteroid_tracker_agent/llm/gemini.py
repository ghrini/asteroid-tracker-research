"""Gemini backend (google-genai) with retries, timeouts and a minimum call spacing.

Facts measured on 2026-10-21 that shaped this design:
- gemini-3.5-flash-lite answers a small structured query in ~0.7 s; gemini-3.8-flash took 105 s for
  the same query (it spends hundreds of hidden "thinking" tokens and was under load). Bulk work uses
  the lite model.
- Temporary 503 "high demand" errors happen, so transient errors are retried with backoff.
- The free tier allows 15 requests/minute per model (error 429 names the limit and the wait). The
  server's own "retry in Ns" is obeyed, a PerDay quota stops retrying, and `min_interval_s` (about
  4.2 s) spaces calls so bulk runs stay under the per-minute limit instead of living on retries.
- `thinking_budget=0` and thinking level MINIMAL are rejected by some models, so we never set them.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time

from asteroid_tracker_agent import config
from asteroid_tracker_agent.llm.base import LLMClient, LLMResponse, Usage

TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
# Keywords the Gemini response_schema rejects (found by a live call 2026-10-21: "Unknown name
# additional_properties"). Our own validator (llm/schema.py) still enforces them on the answer.
UNSUPPORTED_SCHEMA_KEYS = ("additionalProperties", "minLength", "maxLength")


_RETRY_IN = re.compile(r"retry in ([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_RETRY_DELAY = re.compile(r"'retryDelay': '([0-9]+(?:\.[0-9]+)?)s'")


def retry_delay_s(exc: Exception) -> float | None:
    """Seconds the server asked us to wait (rate-limit errors carry 'Please retry in 32.1s')."""
    msg = str(exc)
    for rx in (_RETRY_IN, _RETRY_DELAY):
        m = rx.search(msg)
        if m:
            return float(m.group(1))
    return None


def is_daily_quota(exc: Exception) -> bool:
    return "PerDay" in str(exc)


def to_gemini_schema(schema):
    """Copy of a JSON schema without the keywords Gemini's response_schema does not accept."""
    if isinstance(schema, dict):
        return {k: to_gemini_schema(v) for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}
    if isinstance(schema, list):
        return [to_gemini_schema(v) for v in schema]
    return schema


class GeminiClient(LLMClient):
    def __init__(self, model_id: str | None = None, timeout_s: float = 60.0, max_attempts: int = 4,
                 backoff_s: float = 2.0, min_interval_s: float = 0.0, client=None, sleep=time.sleep,
                 max_server_delay_s: float = 90.0):
        self.model_id = model_id or config.DEFAULT_MODEL_ID
        self.timeout_s, self.max_attempts, self.backoff_s = timeout_s, max_attempts, backoff_s
        self.min_interval_s, self._sleep = min_interval_s, sleep
        self.max_server_delay_s = max_server_delay_s
        self._client = client
        self._last_call = 0.0
        self._lock = threading.Lock()
        self.quota_exhausted = False   # set once a daily quota error is seen; later calls fail without the API

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types
            self._client = genai.Client(http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)))
        return self._client

    def _space_calls(self) -> None:
        if not self.min_interval_s:
            return
        with self._lock:
            wait = self._last_call + self.min_interval_s - time.time()
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.time()

    @staticmethod
    def _classify(exc: Exception) -> tuple[str, bool]:
        """(error_kind, retry?) for an exception from the SDK or the network."""
        code = getattr(exc, "code", None)
        name = type(exc).__name__
        if code == 429 and is_daily_quota(exc):
            return "quota_daily", False
        if code in TRANSIENT_CODES:
            return "transient", True
        if isinstance(code, int) and 400 <= code < 500:
            return "invalid_request", False
        if "Timeout" in name or "timeout" in str(exc).lower():
            return "timeout", True
        if name in ("ConnectError", "ReadError", "RemoteProtocolError", "ConnectionError"):
            return "transient", True
        return "other", False

    def complete_json(self, prompt: str, schema: dict, system: str | None = None,
                      temperature: float = 0.0) -> LLMResponse:
        from google.genai import types

        if self.quota_exhausted:
            return LLMResponse(False, model=self.model_id, attempts=0, error_kind="quota_daily",
                               error="daily quota already exhausted in this process; not calling the API")
        cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=to_gemini_schema(schema),
                                          temperature=temperature, system_instruction=system)
        last_err, last_kind = "", "other"
        t0 = time.time()
        for attempt in range(1, self.max_attempts + 1):
            self._space_calls()
            t_api = time.time()
            try:
                r = self._get_client().models.generate_content(model=self.model_id, contents=prompt, config=cfg)
                api_s = time.time() - t_api
            except Exception as exc:
                last_kind, retry = self._classify(exc)
                last_err = f"{type(exc).__name__}: {str(exc)[:300]}"
                if last_kind == "quota_daily":
                    self.quota_exhausted = True
                if not retry or attempt == self.max_attempts:
                    return LLMResponse(False, model=self.model_id, latency_s=time.time() - t0, attempts=attempt,
                                       error=last_err, error_kind=last_kind)
                asked = retry_delay_s(exc)
                if asked is not None:
                    self._sleep(min(asked + 1.0, self.max_server_delay_s))
                else:
                    self._sleep(self.backoff_s * (2 ** (attempt - 1)) * (0.75 + 0.5 * random.random()))
                continue
            text = (getattr(r, "text", None) or "").strip()
            u = getattr(r, "usage_metadata", None)
            usage = Usage(getattr(u, "prompt_token_count", 0) or 0, getattr(u, "candidates_token_count", 0) or 0,
                          getattr(u, "thoughts_token_count", 0) or 0)
            if not text:
                return LLMResponse(False, "", None, usage, time.time() - t0, self.model_id, attempt,
                                   "the model returned no text", "empty", api_latency_s=api_s)
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            return LLMResponse(True, text, parsed, usage, time.time() - t0, self.model_id, attempt,
                               api_latency_s=api_s)
        return LLMResponse(False, model=self.model_id, latency_s=time.time() - t0, attempts=self.max_attempts,
                           error=last_err, error_kind=last_kind)
