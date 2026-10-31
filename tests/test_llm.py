import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from asteroid_tracker_agent.llm import AuditLog, Budget, InstrumentedLLM, LLMResponse, Usage
from asteroid_tracker_agent.llm import schema as sch
from asteroid_tracker_agent.llm.fake import FakeError, ScriptedLLM
from asteroid_tracker_agent.llm.gemini import (
    GeminiClient,
    is_daily_quota,
    retry_delay_s,
    to_gemini_schema,
)

DECISION = {"type": "object", "additionalProperties": False, "required": ["decision", "confidence", "reason"],
            "properties": {"decision": {"type": "string", "enum": ["accept", "reject", "uncertain"]},
                           "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                           "reason": {"type": "string", "maxLength": 50}}}
GOOD = {"decision": "accept", "confidence": 0.9, "reason": "ok"}


# ------------------------------------------------------------------ schema validator
def test_schema_accepts_a_good_object_and_names_each_problem_in_a_bad_one():
    assert sch.validate(GOOD, DECISION) == []
    bad = {"decision": "maybe", "confidence": 1.5, "reason": "x" * 60, "extra": 1}
    problems = " | ".join(sch.validate(bad, DECISION))
    for needle in ("not one of", "above the maximum", "longer than", "unexpected fields"):
        assert needle in problems
    assert any("missing required field 'decision'" in p for p in sch.validate({}, DECISION))


def test_schema_type_strictness():
    assert sch.validate(True, {"type": "number"})            # bool is not a number
    assert sch.validate(float("nan"), {"type": "number"})    # nor is NaN
    assert sch.validate(1.5, {"type": "integer"})
    assert sch.validate(3, {"type": "number"}) == [] and sch.validate(3, {"type": "integer"}) == []
    assert sch.validate("x", {"type": ["string", "null"]}) == [] and sch.validate(None, {"type": ["string", "null"]}) == []
    assert sch.validate([1, "a"], {"type": "array", "items": {"type": "integer"}})[0].startswith("$[1]")


# ------------------------------------------------------------------ scripted model + instrumentation
def test_scripted_llm_modes():
    assert ScriptedLLM(GOOD).complete_json("p", DECISION).parsed == GOOD
    seq = ScriptedLLM([GOOD, {"decision": "reject", "confidence": 0.1, "reason": "no"}])
    assert [seq.complete_json("p", DECISION).parsed["decision"] for _ in range(3)] == ["accept", "reject", "reject"]
    assert ScriptedLLM(lambda p, s: {"decision": "accept" if "A" in p else "reject", "confidence": 1, "reason": ""}
                       ).complete_json("xAx", DECISION).parsed["decision"] == "accept"
    r = ScriptedLLM(FakeError("busy", "transient")).complete_json("p", DECISION)
    assert not r.ok and r.error_kind == "transient"
    assert ScriptedLLM("{not json").complete_json("p", DECISION).parsed is None


def test_instrumented_flags_bad_json_and_schema_violations_without_raising():
    audit = AuditLog()
    ok = InstrumentedLLM(ScriptedLLM(GOOD), audit).complete_json("p", DECISION)
    assert ok.ok and ok.parsed == GOOD
    bj = InstrumentedLLM(ScriptedLLM("{broken"), audit).complete_json("p", DECISION)
    assert not bj.ok and bj.error_kind == "bad_json"
    sv = InstrumentedLLM(ScriptedLLM({"decision": "maybe", "confidence": 0.5, "reason": "r"}), audit
                         ).complete_json("p", DECISION)
    assert not sv.ok and sv.error_kind == "schema" and sv.schema_problems
    assert [e["error_kind"] for e in audit.events] == [None, "bad_json", "schema"]


def test_budget_stops_calls_before_they_reach_the_model():
    fake = ScriptedLLM(GOOD)
    llm = InstrumentedLLM(fake, budget=Budget(max_calls=2))
    results = [llm.complete_json("p", DECISION) for _ in range(4)]
    assert [r.ok for r in results] == [True, True, False, False]
    assert results[2].error_kind == "budget" and len(fake.calls) == 2


def test_token_budget_counts_usage():
    def big(prompt, schema):
        return LLMResponse(True, json.dumps(GOOD), GOOD, Usage(600, 50, 0), 0.1, "m")
    llm = InstrumentedLLM(ScriptedLLM(big), budget=Budget(max_tokens=1000))
    assert llm.complete_json("p", DECISION).ok and llm.complete_json("p", DECISION).ok
    assert llm.complete_json("p", DECISION).error_kind == "budget"  # 1300 tokens used > 1000


def test_audit_log_records_prompts_usage_and_persists_to_disk(tmp_path):
    path = tmp_path / "logs" / "audit.jsonl"
    audit = AuditLog(path)
    llm = InstrumentedLLM(ScriptedLLM(GOOD), audit, role="vetting")
    llm.complete_json("the prompt text", DECISION, system="sys")
    audit.record({"event": "decision", "tracklet": 5})
    lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
    call = lines[0]
    assert call["event"] == "llm_call" and call["role"] == "vetting" and call["prompt"] == "the prompt text"
    assert call["system"] == "sys" and call["usage"]["prompt_tokens"] > 0 and len(call["prompt_sha"]) == 16
    assert lines[1] == {**lines[1], "event": "decision", "tracklet": 5}


def test_instrumentation_is_thread_safe():
    audit, budget = AuditLog(), Budget()
    llm = InstrumentedLLM(ScriptedLLM(GOOD), audit, budget)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda i: llm.complete_json(f"p{i}", DECISION), range(200)))
    assert all(r.ok for r in results) and budget.calls == 200 and len(audit.events) == 200


# ------------------------------------------------------------------ Gemini client (fake SDK)
class SdkError(Exception):
    def __init__(self, code, msg="boom"):
        super().__init__(msg)
        self.code = code


def sdk_response(text, p=10, o=5, t=7):
    return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
        prompt_token_count=p, candidates_token_count=o, thoughts_token_count=t))


class FakeSdk:
    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


def gem(script, **kw):
    sleeps = []
    client = GeminiClient("test-model", client=FakeSdk(script), sleep=sleeps.append, **kw)
    return client, sleeps


def test_gemini_success_extracts_text_json_and_usage():
    c, _ = gem([sdk_response(json.dumps(GOOD))])
    r = c.complete_json("p", DECISION)
    assert r.ok and r.parsed == GOOD and r.attempts == 1
    assert (r.usage.prompt_tokens, r.usage.output_tokens, r.usage.thinking_tokens) == (10, 5, 7)


def test_gemini_retries_transient_errors_with_growing_backoff_then_succeeds():
    c, sleeps = gem([SdkError(503), SdkError(429), sdk_response(json.dumps(GOOD))], backoff_s=2.0)
    r = c.complete_json("p", DECISION)
    assert r.ok and r.attempts == 3 and len(sleeps) == 2 and sleeps[1] > sleeps[0]
    assert 1.4 <= sleeps[0] <= 2.6  # 2 s with +-25% jitter


def test_gemini_does_not_retry_invalid_requests_and_gives_up_after_max_attempts():
    c, sleeps = gem([SdkError(400, "bad argument")])
    r = c.complete_json("p", DECISION)
    assert not r.ok and r.error_kind == "invalid_request" and r.attempts == 1 and sleeps == []
    c2, sleeps2 = gem([SdkError(503)], max_attempts=3)
    r2 = c2.complete_json("p", DECISION)
    assert not r2.ok and r2.error_kind == "transient" and r2.attempts == 3 and len(sleeps2) == 2
    assert c2._client.calls == 3


def test_gemini_classifies_timeouts_and_empty_answers():
    class ReadTimeout(Exception):
        pass
    c, _ = gem([ReadTimeout("read timed out"), sdk_response(json.dumps(GOOD))])
    assert c.complete_json("p", DECISION).ok  # timeout was retried
    c2, _ = gem([sdk_response("")])
    r = c2.complete_json("p", DECISION)
    assert not r.ok and r.error_kind == "empty"
    c3, _ = gem([sdk_response("not json at all")])
    r3 = c3.complete_json("p", DECISION)
    assert r3.ok and r3.parsed is None  # the instrumentation layer turns this into bad_json


QUOTA_MSG = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota. "
             "Quota exceeded for metric: generate_content_free_tier_requests, limit: 15, model: x\\n"
             "Please retry in 32.173113444s.', 'details': [{'retryDelay': '32s'}]}}")


def test_server_retry_delay_is_obeyed_instead_of_exponential_backoff():
    assert retry_delay_s(Exception(QUOTA_MSG)) == pytest.approx(32.173113444)
    assert retry_delay_s(Exception("something else")) is None
    c, sleeps = gem([SdkError(429, QUOTA_MSG), sdk_response(json.dumps(GOOD))], backoff_s=2.0)
    r = c.complete_json("p", DECISION)
    assert r.ok and r.attempts == 2 and sleeps == [pytest.approx(33.173113444)]


def test_server_delay_is_capped():
    c, sleeps = gem([SdkError(429, "Please retry in 500s."), sdk_response(json.dumps(GOOD))], max_server_delay_s=90.0)
    c.complete_json("p", DECISION)
    assert sleeps == [90.0]


def test_a_daily_quota_stops_retrying_immediately():
    msg = "quotaId: 'GenerateRequestsPerDayPerProjectPerModel-FreeTier' Please retry in 3600s."
    assert is_daily_quota(Exception(msg))
    c, sleeps = gem([SdkError(429, msg)])
    r = c.complete_json("p", DECISION)
    assert not r.ok and r.error_kind == "quota_daily" and r.attempts == 1 and sleeps == []


def test_gemini_spaces_calls_when_asked():
    waits = []
    c = GeminiClient("m", client=FakeSdk([sdk_response(json.dumps(GOOD))]), sleep=waits.append, min_interval_s=5.0)
    c.complete_json("a", DECISION)
    c.complete_json("b", DECISION)
    assert len(waits) == 1 and 0 < waits[0] <= 5.0


def test_schema_sent_to_gemini_drops_unsupported_keywords_but_keeps_the_rest():
    out = to_gemini_schema(DECISION)
    assert "additionalProperties" not in out and "maxLength" not in out["properties"]["reason"]
    assert out["required"] == DECISION["required"] and out["properties"]["decision"]["enum"]
    assert out["properties"]["confidence"]["maximum"] == 1
    assert "additionalProperties" in DECISION  # the original is untouched (our validator still uses it)


@pytest.mark.live
def test_live_gemini_flash_lite_returns_valid_structured_output():
    from asteroid_tracker_agent import config
    llm = InstrumentedLLM(GeminiClient(config.CHEAP_MODEL_ID))
    loose = {**DECISION, "properties": {**DECISION["properties"], "reason": {"type": "string"}}}
    r = llm.complete_json('Two detections 60 minutes apart moving 0.2 deg/day, real/bogus scores 0.99. '
                          'Is this a real moving object?', loose)
    assert r.ok, r.error
    assert r.parsed["decision"] in ("accept", "reject", "uncertain") and r.usage.prompt_tokens > 0
