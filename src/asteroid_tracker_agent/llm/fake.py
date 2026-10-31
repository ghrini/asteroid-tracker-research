"""A scripted stand-in for a model, for deterministic tests and failure injection.

`ScriptedLLM(responder)`: `responder(prompt, schema)` returns one of
- a dict/list/str: the JSON the "model" answers with (str is used verbatim, so malformed JSON can be
  injected);
- an `LLMResponse`: returned as is (use to simulate usage, latency or errors);
- an Exception: converted to a failed response (kind from the exception's `kind` attribute or "other").
`responses` may instead be a list consumed in order (last item repeats).
"""
from __future__ import annotations

import json
import threading
from collections.abc import Callable

from asteroid_tracker_agent.llm.base import LLMClient, LLMResponse, Usage


class FakeError(Exception):
    def __init__(self, message: str, kind: str = "transient"):
        super().__init__(message)
        self.kind = kind


class ScriptedLLM(LLMClient):
    def __init__(self, responder: Callable | list | dict | str | None = None, model_id: str = "scripted"):
        self.model_id = model_id
        self._responder = responder
        self._queue = list(responder) if isinstance(responder, list) else None
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def _next(self, prompt: str, schema: dict):
        if callable(self._responder):
            return self._responder(prompt, schema)
        if self._queue is not None:
            return self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]
        return self._responder if self._responder is not None else {}

    def complete_json(self, prompt: str, schema: dict, system: str | None = None,
                      temperature: float = 0.0) -> LLMResponse:
        with self._lock:
            self.calls.append({"prompt": prompt, "system": system, "temperature": temperature})
            out = self._next(prompt, schema)
        usage = Usage(prompt_tokens=max(1, len(prompt) // 4), output_tokens=20)
        if isinstance(out, LLMResponse):
            return out
        if isinstance(out, Exception):
            return LLMResponse(False, model=self.model_id, error=str(out),
                               error_kind=getattr(out, "kind", "other"))
        text = out if isinstance(out, str) else json.dumps(out)
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        return LLMResponse(True, text, parsed, usage, 0.001, self.model_id)
