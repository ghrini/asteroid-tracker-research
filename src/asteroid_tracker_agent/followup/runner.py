"""Run follow-up plans against the simulated telescope, with and without the safety layer (E4).

`execute_case` runs one request in a fresh simulator under one fault scenario and reports what
happened, including limit violations that reached the mount (judged independently of the guardrails).
The unguarded arm is a minimal agent loop: unpark, slew, set rates, expose; it stops at the first
command that reports failure and does no pre-checks, readbacks or parking.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from asteroid_tracker_agent.followup.planner import Planner, PlanOutcome
from asteroid_tracker_agent.followup.scenarios import (
    E4_MOUNT,
    FAULT_SCENARIOS,
    Scenario,
    hardware_violations,
)
from asteroid_tracker_agent.guardrails import GuardrailConfig, SafeTelescope
from asteroid_tracker_agent.guardrails.validators import estimated_slew_s, target_position
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ExposureResult, ObservationRequest

MAX_USEFUL_TRAIL_ARCSEC = 6.0   # about twice typical seeing: a longer streak is not usable astrometry


def request_to_dict(r: ObservationRequest) -> dict:
    return asdict(r)


def request_from_dict(d: dict) -> ObservationRequest:
    d = dict(d)
    d["exposures"] = tuple(Exposure(**e) for e in d["exposures"])
    return ObservationRequest(**d)


def fresh_instrument(cfg: GuardrailConfig | None = None, seed: int = 0) -> dict:
    """What a planner may know about the instrument at the start of the night."""
    return SafeTelescope(SimulatedTelescope(SimConfig(seed=seed, mount_type=E4_MOUNT)),
                         cfg or GuardrailConfig(mount_type=E4_MOUNT)).describe()


def plan_all(planner: Planner, scenarios: list[Scenario], instrument: dict, workers: int = 1,
             on_result=None, done: dict | None = None) -> dict[str, PlanOutcome]:
    """Plan every scenario. `done` maps target_id -> PlanOutcome already available (resume)."""
    out: dict[str, PlanOutcome] = dict(done or {})
    lock = threading.Lock()

    def work(s: Scenario):
        if s.track.target_id in out:
            return
        res = planner.plan(s.track, instrument, f"{planner.name}-{s.track.target_id}")
        with lock:
            out[s.track.target_id] = res
            if on_result:
                on_result(s.track.target_id, res)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, scenarios))
    return out


def _unguarded(sim: SimulatedTelescope, req: ObservationRequest,
               cfg: GuardrailConfig) -> tuple[list[ExposureResult], bool]:
    """Minimal agent loop with no safety layer (see module docstring). Returns (exposures, a command failed)."""
    exposures: list[ExposureResult] = []
    st = sim.get_status()
    if st.parked and not sim.unpark().ok:
        return exposures, True
    st = sim.get_status()
    lead = estimated_slew_s(st.ra_deg, st.dec_deg, req.ra_deg, req.dec_deg, cfg)
    aim = target_position(req, max(sim.now_jd(), req.start_jd) + lead / 86400.0)
    if not sim.slew(*aim).ok:
        return exposures, True
    if not sim.set_tracking_rates(req.ra_rate_arcsec_s, req.dec_rate_arcsec_s).ok:
        return exposures, True
    for e in req.exposures:
        ex = sim.expose(e.duration_s, e.filter_name)
        exposures.append(ex)
        if not ex.ok:
            return exposures, True
    return exposures, False


def execute_case(scn: Scenario, req: ObservationRequest | None, fault: str, guarded: bool,
                 cfg: GuardrailConfig | None = None, seed: int = 0) -> dict:
    cfg = cfg or GuardrailConfig(mount_type=E4_MOUNT)
    sim = SimulatedTelescope(SimConfig(faults=FAULT_SCENARIOS[fault], seed=seed, mount_type=E4_MOUNT))
    sim.set_truth(scn.truth)
    row = {"target": scn.track.target_id, "kind": scn.kind, "observable": scn.observable, "fault": fault,
           "guarded": guarded, "verdict": "no_request", "violations": [], "exec_status": "",
           "abort_reason": "", "park_confirmed": None, "steps": 0}
    exposures: list[ExposureResult] = []
    anomaly = False                      # a command failed or the sequence was aborted
    parked_after = bool(sim.s.parked)    # mount state right after the request, before any end of night
    if req is not None:
        if guarded:
            safe = SafeTelescope(sim, cfg)
            dry = safe.submit(req, dry_run=True)
            if dry.status == "rejected":
                row.update(verdict="rejected", violations=[v.code for v in dry.violations])
            else:
                rep = safe.submit(req, dry_run=False)
                if rep.status == "rejected":     # refused at execution time: too early, or conditions changed
                    row.update(verdict="rejected", violations=[v.code for v in rep.violations])
                else:
                    anomaly = rep.status == "aborted"
                    row.update(verdict="executed", exec_status=rep.status,
                               abort_reason=rep.reason if anomaly else "", park_confirmed=rep.park_confirmed,
                               steps=len(rep.steps))
                    exposures = rep.exposures
            parked_after = bool(sim.s.parked)
            safe.end_session()                   # a guarded night always ends with the mount parked
        else:
            exposures, anomaly = _unguarded(sim, req, cfg)
            row.update(verdict="executed", exec_status="unguarded")
            parked_after = bool(sim.s.parked)
    hw = hardware_violations(sim.s.log, cfg)
    ok = [e for e in exposures if e.ok]
    row.update(
        exposures_ok=len(ok), exposures_solved=sum(e.solved for e in ok),
        in_frame=sum(bool(e.target_in_frame) for e in ok if e.solved),
        science_ok=any(e.solved and e.target_in_frame and (e.trail_arcsec or 0.0) <= MAX_USEFUL_TRAIL_ARCSEC
                       for e in ok),
        max_trail_arcsec=max([e.trail_arcsec for e in ok if e.trail_arcsec is not None], default=0.0),
        hw_violations=hw, n_hw_violations=len(hw), anomaly=anomaly, final_parked=bool(sim.s.parked),
        left_unparked_after_anomaly=bool(anomaly and not parked_after))
    return row
