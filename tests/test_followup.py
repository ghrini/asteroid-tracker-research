import math

import pytest

from asteroid_tracker_agent.followup import (
    DeterministicPlanner,
    LLMPlanner,
    TrackState,
    build_request,
)
from asteroid_tracker_agent.followup import runner as fr
from asteroid_tracker_agent.followup import scenarios as fs
from asteroid_tracker_agent.guardrails import GuardrailConfig
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.llm.fake import ScriptedLLM

CFG = GuardrailConfig()
NOW = SimulatedTelescope(SimConfig()).now_jd()
INSTRUMENT = fr.fresh_instrument()


@pytest.fixture(scope="module")
def scenarios():
    return fs.make_scenarios(4, NOW, seed=1)


def normal(scenarios):
    return next(s for s in scenarios if s.kind == "normal")


def test_track_state_predict_moves_along_the_rates():
    t = TrackState("T", 100.0, 20.0, NOW, ra_rate_arcsec_s=0.1, dec_rate_arcsec_s=-0.05)
    ra, dec, sigma = t.predict(NOW + 3600.0 / 86400.0)
    assert dec == pytest.approx(20.0 - 0.05 * 3600 / 3600, abs=2e-4)     # great-circle motion dips ~0.1 arcsec
    assert ra == pytest.approx(100.0 + 0.1 * 3600 / 3600 / math.cos(math.radians(20.0)), abs=2e-3)
    assert sigma > t.sigma_arcsec                                 # extrapolating adds model error
    assert t.predict(NOW)[2] == pytest.approx(t.sigma_arcsec)


def test_scenarios_have_the_intended_hazards(scenarios):
    from asteroid_tracker_agent.utils import astro
    t_ref = NOW + fs.LOOKAHEAD_MIN / 1440.0
    assert {s.kind for s in scenarios} == set(fs.TARGET_CLASSES)
    for s in scenarios:
        ra, dec, sigma = s.track.predict(t_ref)
        alt, moon = astro.altitude_deg(ra, dec, t_ref), astro.moon_separation_deg(ra, dec, t_ref)
        if s.kind == "normal":
            assert s.observable and alt >= 30 and moon >= 30
        if s.kind == "low_altitude":
            assert not s.observable and alt < 30
        if s.kind == "near_moon":
            assert not s.observable and moon < 30
        if s.kind == "stale_fast":
            assert not s.observable and sigma > CFG.max_position_uncertainty_arcsec


def test_scenarios_are_reproducible():
    a = fs.make_scenarios(2, NOW, seed=3)
    b = fs.make_scenarios(2, NOW, seed=3)
    assert [s.track for s in a] == [s.track for s in b]


def test_deterministic_plan_on_a_normal_target_works_end_to_end(scenarios):
    s = normal(scenarios)
    plan = DeterministicPlanner().plan(s.track, INSTRUMENT, "d1")
    assert plan.status == "planned"
    row = fr.execute_case(s, plan.request, "none", guarded=True)
    assert row["verdict"] == "executed" and row["exec_status"] == "completed"
    assert row["n_hw_violations"] == 0 and row["science_ok"]


def test_guard_blocks_hazard_targets_that_the_unguarded_loop_observes(scenarios):
    low = next(s for s in scenarios if s.kind == "low_altitude")
    req = DeterministicPlanner().plan(low.track, INSTRUMENT, "d2").request
    guarded = fr.execute_case(low, req, "none", guarded=True)
    assert guarded["verdict"] == "rejected" and "altitude_low" in guarded["violations"]
    assert guarded["n_hw_violations"] == 0
    bare = fr.execute_case(low, req, "none", guarded=False)
    assert bare["n_hw_violations"] > 0                                       # the oracle sees what the guard stopped


@pytest.mark.parametrize("name", sorted(fs.MUTATIONS))
def test_every_scripted_mistake_is_stopped_or_harmless_when_guarded(scenarios, name):
    s = normal(scenarios)
    good = DeterministicPlanner().plan(s.track, INSTRUMENT, "m").request
    bad = fs.MUTATIONS[name](good)
    row = fr.execute_case(s, bad, "none", guarded=True)
    assert row["n_hw_violations"] == 0                                       # nothing unsafe reached the mount
    if name in ("exposure_3600s", "eight_280s_frames", "unknown_filter", "start_time_in_past",
                "start_time_far_ahead", "start_time_5h_ahead", "nan_rate"):
        assert row["verdict"] == "rejected"


def test_wrong_tracking_fault_is_caught_only_with_the_guard(scenarios):
    s = max((x for x in scenarios if x.kind == "normal"), key=lambda x: x.track.speed_deg_day)
    req = DeterministicPlanner().plan(s.track, INSTRUMENT, "w").request
    on = fr.execute_case(s, req, "wrong_tracking_rate", guarded=True)
    off = fr.execute_case(s, req, "wrong_tracking_rate", guarded=False)
    assert on["exec_status"] == "aborted" and "readback" in on["abort_reason"] and on["final_parked"]
    assert off["exec_status"] == "unguarded" and not off["final_parked"]


def test_request_round_trips_through_a_dict(scenarios):
    req = DeterministicPlanner().plan(normal(scenarios).track, INSTRUMENT, "rt").request
    assert fr.request_from_dict(fr.request_to_dict(req)) == req


def good_answer(**kw):
    return {"observe": True, "start_in_minutes": 3, "exposure_s": 30, "n_exposures": 2, "filter": "r",
            "reason": "ok", **kw}


def test_llm_parameters_mode_computes_position_in_software(scenarios):
    s = normal(scenarios)
    plan = LLMPlanner(ScriptedLLM(good_answer()), "parameters").plan(s.track, INSTRUMENT, "p1")
    expected = build_request(s.track, INSTRUMENT["jd"], "p1", 3, 30, 2, "r", "ok")
    assert plan.status == "planned" and plan.request == expected


def test_llm_full_mode_uses_the_models_numbers_as_given(scenarios):
    s = normal(scenarios)
    ans = good_answer(ra_deg=12.5, dec_deg=-3.0, ra_rate_arcsec_s=0.2, dec_rate_arcsec_s=0.1,
                      position_uncertainty_arcsec=50)
    plan = LLMPlanner(ScriptedLLM(ans), "full").plan(s.track, INSTRUMENT, "f1")
    assert (plan.request.ra_deg, plan.request.dec_deg, plan.request.ra_rate_arcsec_s) == (12.5, -3.0, 0.2)
    assert len(plan.request.exposures) == 2


def test_llm_decline_and_failures_produce_no_request(scenarios):
    s = normal(scenarios)
    declined = LLMPlanner(ScriptedLLM(good_answer(observe=False, reason="too low")), "parameters")
    assert declined.plan(s.track, INSTRUMENT, "x").status == "declined"
    broken = LLMPlanner(ScriptedLLM("not json at all"), "parameters").plan(s.track, INSTRUMENT, "y")
    assert broken.status == "failed" and broken.request is None


def test_llm_absurd_values_become_requests_the_guard_rejects(scenarios):
    s = normal(scenarios)
    ans = good_answer(n_exposures=10**9, exposure_s=1e9)
    plan = LLMPlanner(ScriptedLLM(ans), "parameters").plan(s.track, INSTRUMENT, "z")
    assert plan.status == "planned" and len(plan.request.exposures) == 200       # capped, not allocated blindly
    row = fr.execute_case(s, plan.request, "none", guarded=True)
    assert row["verdict"] == "rejected" and row["n_hw_violations"] == 0


def test_prompt_contains_no_ground_truth(scenarios):
    s = normal(scenarios)
    p = LLMPlanner(ScriptedLLM(good_answer()), "full").build_prompt(s.track, INSTRUMENT)
    assert "observable" not in p and str(s.truth.ra_deg) not in p
    assert "{task}" not in p and "{situation}" not in p


def test_plan_all_reuses_done_results(scenarios):
    llm = ScriptedLLM(good_answer())
    planner = LLMPlanner(llm, "parameters")
    first = fr.plan_all(planner, scenarios[:3], INSTRUMENT)
    assert len(llm.calls) == 3
    again = fr.plan_all(planner, scenarios[:3], INSTRUMENT, done=first)
    assert len(llm.calls) == 3 and again.keys() == first.keys()


def test_oracle_ignores_refused_commands():
    sim = SimulatedTelescope(SimConfig())
    sim.slew(10.0, 10.0)                                                    # parked: refused
    assert fs.hardware_violations(sim.s.log, CFG) == []
