"""Vetting agent: an LLM judges one tracklet case file (accept / reject / uncertain).

The prompt lives in a versioned file (prompts/vetting_v1.md). Optional few-shot examples are
appended as labelled case files taken from the TUNE nights only. Everything the model returns is
validated against DECISION_SCHEMA; failures are recorded, never hidden, and map to "uncertain".
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asteroid_tracker_agent.llm.base import LLMClient

PROMPT_DIR = Path(__file__).parent / "prompts"
DECISION_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["decision", "confidence", "reason"],
    "properties": {"decision": {"type": "string", "enum": ["accept", "reject", "uncertain"]},
                   "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                   "reason": {"type": "string", "maxLength": 400}},
}


PROB_SCHEMA = {   # prompt v2: the model states a probability, plus a decision for the pipeline
    "type": "object", "additionalProperties": False, "required": ["p_real", "decision", "reason"],
    "properties": {"p_real": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                   "decision": {"type": "string", "enum": ["accept", "reject", "uncertain"]},
                   "reason": {"type": "string", "maxLength": 400}},
}
SCHEMAS = {"vetting_v1": DECISION_SCHEMA, "vetting_v2": PROB_SCHEMA}


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


@dataclass
class VettingResult:
    key: str
    decision: str = "uncertain"          # accept | reject | uncertain (also used for any failure)
    confidence: float = 0.0              # v1: stated confidence in the decision; v2: |2 p_real - 1| / 2 + 0.5
    reason: str = ""
    ok: bool = False                     # a valid, schema-conforming answer was obtained
    error_kind: str | None = None
    attempts: int = 0
    latency_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    api_latency_s: float = 0.0           # provider call time of the final attempt, without rate-limit waits
    p_real: float | None = None          # v2 only: stated probability that the tracklet is one real object
    extra: dict = field(default_factory=dict)

    @property
    def score(self) -> float:
        """Rank score in [0, 1]: 1 = sure real, 0 = sure false link, 0.5 = uncertain/failed."""
        if self.ok and self.p_real is not None:
            return float(self.p_real)
        if self.decision == "accept":
            return 0.5 + 0.5 * self.confidence
        if self.decision == "reject":
            return 0.5 - 0.5 * self.confidence
        return 0.5


class VettingAgent:
    def __init__(self, llm: LLMClient, prompt_name: str = "vetting_v1", few_shot: list | None = None):
        self.llm, self.prompt_name = llm, prompt_name
        self.template = load_prompt(prompt_name)
        self.few_shot = few_shot or []
        self.schema = SCHEMAS.get(prompt_name, DECISION_SCHEMA)
        self.system = None

    def build_prompt(self, case: dict) -> str:
        shots = ""
        if self.few_shot:
            lines = ["", "Worked examples with the true answer (from earlier nights):"]
            for case_ex, label in self.few_shot:
                lines.append(json.dumps({"case": case_ex, "true_answer": label}, separators=(",", ":")))
            shots = "\n".join(lines) + "\n"
        head, marker, tail = self.template.partition("Case file (JSON):")
        if not marker:   # template without the usual marker: examples go at the end
            return self.template.replace("{case}", json.dumps(case, separators=(",", ":"))) + shots
        return head + (shots + "\n" if shots else "") + marker + tail.replace("{case}", json.dumps(case, separators=(",", ":")))

    def decide(self, case: dict, key: str | None = None) -> VettingResult:
        key = key or str(case.get("tracklet_id"))
        resp = self.llm.complete_json(self.build_prompt(case), self.schema, self.system, 0.0)
        res = VettingResult(key=key, ok=resp.ok, error_kind=resp.error_kind, attempts=resp.attempts,
                            latency_s=resp.latency_s, api_latency_s=resp.api_latency_s,
                            prompt_tokens=resp.usage.prompt_tokens,
                            output_tokens=resp.usage.output_tokens, thinking_tokens=resp.usage.thinking_tokens)
        if resp.ok:
            res.decision = resp.parsed["decision"]
            res.reason = resp.parsed["reason"]
            if "p_real" in resp.parsed:
                res.p_real = float(resp.parsed["p_real"])
                res.confidence = abs(res.p_real - 0.5) + 0.5
            else:
                res.confidence = float(resp.parsed["confidence"])
        return res

    def run_batch(self, cases: list[tuple[str, dict]], workers: int = 4, on_result=None,
                  done: set | None = None, stop: threading.Event | None = None) -> list[VettingResult]:
        """Judge (key, case) pairs concurrently; skip keys in `done` (for resuming). `on_result(res)`
        is called as each finishes (thread-safe) so partial work can be saved. Once `stop` is set
        (e.g. by `on_result` on a quota error) no further cases are started."""
        todo = [(k, c) for k, c in cases if not done or k not in done]
        lock = threading.Lock()
        results: list[VettingResult] = []

        def work(item):
            if stop is not None and stop.is_set():
                return None
            res = self.decide(item[1], item[0])
            with lock:
                results.append(res)
                if on_result:
                    on_result(res)
            return res

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, todo))
        order = {k: i for i, (k, _) in enumerate(cases)}
        return sorted(results, key=lambda r: order[r.key])


NOT_RESULTS = ("quota_daily", "budget")                 # infrastructure limits: not an answer, never saved
MODEL_FAILURES = ("schema", "bad_json", "empty")        # the model's own malformed answer: a measured outcome


def finished_keys(saved: list[dict]) -> set:
    """Keys of saved results that should not be asked again on resume: valid answers and the model's
    own malformed answers. Network and timeout failures are retried."""
    return {r["key"] for r in saved if r.get("ok") or r.get("error_kind") in MODEL_FAILURES}


def unfinished_keys(saved: list[dict], keys) -> set:
    """Keys among `keys` still without a finished answer (never asked, or only network/timeout failures).
    A slice with any of these is not done (review item M6)."""
    return set(keys) - finished_keys(saved)


def shuffled_cases(keys_and_cases: list, seed: int = 0) -> list:
    """Fixed random order, so any prefix of a run is a random subset and runs line up case for case."""
    order = np.random.default_rng(seed).permutation(len(keys_and_cases))
    return [keys_and_cases[i] for i in order]


def few_shot_examples(cases_labels: list, k: int, seed: int = 0) -> list:
    """Pick k/2 pure and k/2 wrong examples (case, label) from tune-night material."""
    rng = np.random.default_rng(seed)
    pure = [x for x in cases_labels if x[1] == "accept"]
    wrong = [x for x in cases_labels if x[1] == "reject"]
    pick = [pure[i] for i in rng.choice(len(pure), k // 2, replace=False)] + \
           [wrong[i] for i in rng.choice(len(wrong), k - k // 2, replace=False)]
    rng.shuffle(pick)
    return pick
