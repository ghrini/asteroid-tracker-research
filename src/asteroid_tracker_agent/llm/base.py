"""Model-agnostic LLM interface, audit log and spend caps.

Every model call in this project goes through `InstrumentedLLM`, which (1) refuses to call once a
budget is exhausted, (2) records the full prompt, response, token usage, latency, attempts and any
error in a JSONL audit log, and (3) never raises for model-side failures: it returns an
`LLMResponse` with `ok=False` and an `error_kind`, because failures are a measured outcome
(experiment E4), not exceptions to hide.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from asteroid_tracker_agent.llm import schema as schema_mod

ERROR_KINDS = ("transient", "invalid_request", "timeout", "empty", "bad_json", "schema", "budget",
               "quota_daily", "other")


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.output_tokens + self.thinking_tokens

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.output_tokens += other.output_tokens
        self.thinking_tokens += other.thinking_tokens


@dataclass
class LLMResponse:
    ok: bool
    text: str = ""
    parsed: Any = None
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    model: str = ""
    attempts: int = 1
    error: str | None = None
    error_kind: str | None = None
    schema_problems: list = field(default_factory=list)
    api_latency_s: float = 0.0   # time inside the provider call of the final attempt (excludes rate-limit waits)


class LLMClient(ABC):
    model_id: str

    @abstractmethod
    def complete_json(self, prompt: str, schema: dict, system: str | None = None,
                      temperature: float = 0.0) -> LLMResponse:
        """Ask for a JSON object matching `schema`. Must not raise for model-side failures."""


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Hard caps on calls and tokens. `check()` is called before every request."""

    def __init__(self, max_calls: int | None = None, max_tokens: int | None = None):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.calls, self.usage = 0, Usage()
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"call budget of {self.max_calls} reached")
            if self.max_tokens is not None and self.usage.total >= self.max_tokens:
                raise BudgetExceeded(f"token budget of {self.max_tokens} reached")

    def record(self, usage: Usage) -> None:
        with self._lock:
            self.calls += 1
            self.usage.add(usage)


class AuditLog:
    """Append-only JSONL log, safe to share between threads. `path=None` keeps events in memory only."""

    def __init__(self, path: str | Path | None = None, keep_in_memory: bool = True):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events: list[dict] = [] if keep_in_memory else None
        self._lock = threading.Lock()

    def record(self, event: dict) -> None:
        event = {"t": time.time(), **event}
        with self._lock:
            if self.events is not None:
                self.events.append(event)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, default=str) + "\n")

    __call__ = record  # an AuditLog can be passed anywhere a callable(event) is expected


class InstrumentedLLM(LLMClient):
    """Wraps any client with budget enforcement, schema checking and auditing."""

    def __init__(self, client: LLMClient, audit: AuditLog | None = None, budget: Budget | None = None,
                 role: str = ""):
        self.client, self.audit, self.budget, self.role = client, audit or AuditLog(), budget or Budget(), role
        self.model_id = client.model_id

    def complete_json(self, prompt: str, schema: dict, system: str | None = None,
                      temperature: float = 0.0) -> LLMResponse:
        try:
            self.budget.check()
        except BudgetExceeded as exc:
            resp = LLMResponse(False, model=self.model_id, error=str(exc), error_kind="budget", attempts=0)
            self.audit.record({"event": "llm_call", "role": self.role, "model": self.model_id,
                               "ok": False, "error_kind": "budget", "error": str(exc)})
            return resp
        resp = self.client.complete_json(prompt, schema, system, temperature)
        if resp.ok:
            if resp.parsed is None:
                resp.ok, resp.error_kind, resp.error = False, "bad_json", "response was not valid JSON"
            else:
                resp.schema_problems = schema_mod.validate(resp.parsed, schema)
                if resp.schema_problems:
                    resp.ok, resp.error_kind = False, "schema"
                    resp.error = "; ".join(resp.schema_problems[:3])
        self.budget.record(resp.usage)
        self.audit.record({
            "event": "llm_call", "role": self.role, "model": resp.model or self.model_id,
            "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16], "prompt": prompt,
            "system": system, "response": resp.text, "ok": resp.ok, "error_kind": resp.error_kind,
            "error": resp.error, "latency_s": round(resp.latency_s, 3),
            "api_latency_s": round(resp.api_latency_s, 3), "attempts": resp.attempts,
            "usage": asdict(resp.usage)})
        return resp
