#!/usr/bin/env python3
"""
Record the simulated telescope in five situations and write one self-contained animated web page.

No LLM, no network, no API key. The page (docs/figures/telescope_animation.html) embeds everything it
shows: mount and asteroid positions come from the simulator's own state at each moment; the star
pattern and star brightness in the camera view are made up (the simulator has no images).

Usage:
    python scripts/make_telescope_animation.py
    Invoke-Item docs/figures/telescope_animation.html      # opens it in your browser (PowerShell)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from asteroid_tracker_agent.followup import DeterministicPlanner
from asteroid_tracker_agent.followup import runner as fr
from asteroid_tracker_agent.followup import scenarios as fs
from asteroid_tracker_agent.guardrails import GuardrailConfig, SafeTelescope
from asteroid_tracker_agent.guardrails.validators import target_position
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, sky_offsets_arcsec

CFG = GuardrailConfig(mount_type=fs.E4_MOUNT)       # the E4 setting (no mount limits), see followup/scenarios.py
LIMIT_BLUR = fr.MAX_USEFUL_TRAIL_ARCSEC
SAMPLES_PER_EXPOSURE = 25
STAR_RADIUS_ARCSEC = 900.0
TEMPLATE = Path(__file__).with_name("telescope_animation_template.html")


def r3(x) -> float:
    return round(float(x), 3)


class TraceSim(SimulatedTelescope):
    """The simulator plus a time-stamped record of everything the page needs to replay a run."""

    def __init__(self, config: SimConfig, ref: tuple[float, float], n_planned: int):
        super().__init__(config)
        self.ref, self.T0, self.n_planned = ref, config.start_jd, n_planned
        self.events: list[dict] = []
        self.frames: list[dict] = []
        self.mapkeys: list[dict] = []
        self.exposure_log: list[dict] = []
        self.rates: dict | None = None
        self.abort_t: float | None = None
        self._key()

    def _t(self, jd: float | None = None) -> float:
        return ((self.jd if jd is None else jd) - self.T0) * 86400.0

    def _key(self) -> None:
        ra, dec = self._mount_position(self.jd)
        self.mapkeys.append({"t": r3(self._t()), "ra": r3(ra), "dec": r3(dec)})

    def event(self, text: str, tone: str = "info", phase: str | None = None, ptone: str = "", t: float | None = None,
              rank: int = 1):
        """`rank` orders events that happen at the same simulated moment: the step itself (1), the gate's
        readback check (2), the gate's decision to stop (3), the abort (4), the park (5)."""
        self.events.append({"t": r3(self._t() if t is None else t), "text": text, "tone": tone, "phase": phase,
                            "ptone": ptone, "rank": rank})

    def _frame(self, jd: float | None = None) -> None:
        jd = self.jd if jd is None else jd
        ra, dec = self._mount_position(jd)
        if float(angular_sep_arcsec(ra, dec, *self.ref)) > 3 * 3600.0 or self.truth is None:
            return                                   # the mount is not pointing near the target
        tra, tdec = self.truth.position(jd)
        me, mn = sky_offsets_arcsec(ra, dec, *self.ref)
        te, tn = sky_offsets_arcsec(tra, tdec, *self.ref)
        self.frames.append({"t": r3(self._t(jd)), "me": r3(me), "mn": r3(mn), "te": r3(te), "tn": r3(tn),
                            "alt": r3(astro.altitude_deg(tra, tdec, jd))})

    # ------------------------------------------------------------------ commands
    def unpark(self):
        res = super().unpark()
        self.event("Mount unparks and starts tracking the stars" if res.ok else f"Unpark failed: {res.message}",
                   "ok" if res.ok else "stop", phase="Unparked" if res.ok else "Command failed")
        self._key()
        return res

    def slew(self, ra_deg, dec_deg):
        self._key()
        t0 = self._t()
        res = super().slew(ra_deg, dec_deg)
        if not res.ok:
            self.event(f"Slew failed: {res.message}", "stop", phase="Command failed", ptone="stop")
            return res
        self.event("Slewing to the asteroid's predicted position", phase="Slewing", t=t0)
        self._key()
        err = float(angular_sep_arcsec(self.s.ra, self.s.dec, ra_deg, dec_deg))
        self.event(f"Arrived. Pointing is off by {err:.0f} arcsec", "ok", phase="Pointing at the asteroid")
        self._frame()
        return res

    def wait_until(self, jd):
        t0 = self._t()
        res = super().wait_until(jd)
        if self._t() > t0:
            self.event(f"Waiting {self._t() - t0:.0f} s for the planned start time", phase="Waiting for the start time", t=t0)
            self._key()
        return res

    def set_tracking_rates(self, ra_rate_arcsec_s, dec_rate_arcsec_s):
        res = super().set_tracking_rates(ra_rate_arcsec_s, dec_rate_arcsec_s)
        if res.ok and ra_rate_arcsec_s == 0.0 and dec_rate_arcsec_s == 0.0 and self.rates is not None:
            self.event("Pictures done: mount back to tracking the stars", "ok", phase="Back to tracking the stars")
            self._frame()
            return res
        if res.ok:
            self.rates = {"t": r3(self._t()), "cmd": [r3(ra_rate_arcsec_s), r3(dec_rate_arcsec_s)],
                          "act": [r3(self.s.applied_rates[0]), r3(self.s.applied_rates[1])]}
            self.event(f"Tracking rate {ra_rate_arcsec_s:+.3f}, {dec_rate_arcsec_s:+.3f} arcsec/s sent to the mount",
                       phase="Tracking")
            self._frame()
        else:
            self.event(f"Setting the tracking rate failed: {res.message}", "stop", phase="Command failed", ptone="stop")
        return res

    def expose(self, duration_s, filter_name="r"):
        jd0 = self.jd
        i = len(self.exposure_log) + 1
        res = super().expose(duration_s, filter_name)
        t0 = self._t(jd0)
        if not res.ok:
            self.event(f"Exposure {i} failed: {res.message}", "stop", phase="Command failed", ptone="stop", t=t0)
            return res
        for jd in jd0 + np.linspace(0.0, duration_s, SAMPLES_PER_EXPOSURE) / 86400.0:
            self._frame(float(jd))
        self._frame()
        trail = float(res.trail_arcsec or 0.0)
        usable = bool(res.solved and res.target_in_frame and trail <= LIMIT_BLUR)
        self.exposure_log.append({"i": i, "t0": r3(t0), "t1": r3(t0 + duration_s), "trail": r3(trail),
                                  "in_frame": bool(res.target_in_frame), "solved": bool(res.solved), "usable": usable})
        self.event(f"Exposure {i}: {duration_s:.0f} s, filter {filter_name}", phase=f"Exposing {i} of {self.n_planned}", t=t0)
        self.event(f"Exposure {i} done: asteroid blurred over {trail:.1f} arcsec ({'usable' if usable else 'too blurred to use'})",
                   "ok" if usable else "warn", t=t0 + duration_s)
        return res

    def abort(self):
        res = super().abort()
        self.abort_t = self._t()
        self.event("Motion and exposure stopped", "stop", rank=4)
        self._key()
        return res

    def park(self):
        res = super().park()
        self.event("Mount parked", "ok", phase="Parked (safe)", ptone="ok", rank=5)
        self._key()
        return res


def make_stars(seed: int, n: int = 170) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-STAR_RADIUS_ARCSEC, STAR_RADIUS_ARCSEC, (n, 2))
    bright = rng.random(n) ** 3
    return [[round(float(e), 1), round(float(nn), 1), round(float(b), 2)] for (e, nn), b in zip(pos, bright, strict=True)]


def record(name, story, scn, req, fault, guarded, now_jd, seed):
    ref = scn.truth.position(now_jd + 100.0 / 86400.0)
    sim = TraceSim(SimConfig(faults=fs.FAULT_SCENARIOS[fault], seed=1, mount_type=fs.E4_MOUNT), ref, len(req.exposures))
    sim.set_truth(scn.truth)
    sim.event("Mount is parked and waiting for a plan", phase="Parked, waiting", t=0.0)
    ra_s, dec_s = target_position(req, req.start_jd)
    alt0 = float(astro.altitude_deg(ra_s, dec_s, req.start_jd))
    refused, report, gate_msgs = False, None, []
    if guarded:
        safe = SafeTelescope(sim, CFG)
        dry = safe.submit(req, dry_run=True)
        if dry.status == "rejected":
            refused = True
            gate_msgs = [v.message for v in dry.violations]
            more = f" (and {len(gate_msgs) - 1} more failed checks)" if len(gate_msgs) > 1 else ""
            sim.event("Safety gate REFUSES the plan: " + gate_msgs[0] + more, "stop", phase="Refused by the safety gate",
                      ptone="stop", t=0.0)
        else:
            sim.event("Safety gate checked the plan: height, Moon distance, Sun, speed and exposure length are all within limits",
                      "ok", t=0.0)
            report = safe.submit(req, dry_run=False)
            if report.status == "completed":
                safe.end_session("end of the demo night")      # a night always ends with the mount parked
    else:
        fr._unguarded(sim, req, CFG)

    if report is not None and sim.rates is not None:     # what the gate did with the tracking-rate readback
        same = np.hypot(sim.rates["cmd"][0] - sim.rates["act"][0], sim.rates["cmd"][1] - sim.rates["act"][1]) < CFG.rate_readback_tol_arcsec_s
        sim.event("Safety gate read the tracking rate back from the mount: it matches" if same else
                  f"Safety gate read the rate back: the mount reports {sim.rates['act'][0]:+.3f}, {sim.rates['act'][1]:+.3f} "
                  f"but {sim.rates['cmd'][0]:+.3f}, {sim.rates['cmd'][1]:+.3f} was sent",
                  "ok" if same else "stop", t=sim.rates["t"], rank=2)
    aborted = report is not None and report.status == "aborted"
    if aborted and sim.abort_t is not None:
        sim.event("Safety gate STOPS the sequence and parks the mount", "stop",
                  phase="Stopped and parked by the safety gate", ptone="ok", t=sim.abort_t, rank=3)
        for e in sim.events:                               # the chip should read the gate's decision, not just "Parked"
            if e["text"] == "Mount parked":
                e["phase"], e["ptone"] = "Stopped and parked by the safety gate", "ok"

    last_t = max([e["t"] for e in sim.events] + [f["t"] for f in sim.frames])
    t_end = 8.0 if refused else r3(last_t + 6.0)
    exps = sim.exposure_log
    hw = fs.hardware_violations(sim.s.log, CFG)
    if not refused and not aborted:
        if guarded:
            sim.event("Sequence complete; mount parked for the night", "ok", phase="Done, parked (safe)", ptone="ok", t=t_end)
        else:
            sim.event("Sequence finished. The mount is still unparked and tracking" if not sim.s.parked else "Sequence finished",
                      "warn" if not sim.s.parked else "info", phase="Finished (mount left running)", ptone="stop", t=t_end)
    if hw and not guarded:
        sim.event(f"Limit violation reached the mount: height above the horizon below {CFG.min_altitude_deg:.0f} deg "
                  f"during {sum(v == 'altitude_low' for v in hw)} exposures", "stop", t=last_t)

    n_ok = sum(e["usable"] for e in exps)
    if refused:
        verdict = f"<b>Result:</b> refused before anything moved. {gate_msgs[0]}."
    elif aborted:
        verdict = ("<b>Result:</b> the safety gate caught the faulty tracking rate before any picture was taken, "
                   "stopped, and parked the mount. Nothing was left running.")
    elif guarded:
        verdict = f"<b>Result:</b> all {len(exps)} pictures usable (asteroid blur about {exps[0]['trail']:.1f} arcsec each, limit {LIMIT_BLUR:.0f})."
    elif hw:
        verdict = (f"<b>Result:</b> the telescope observed a target that was {alt0:.0f}° above the horizon, below the "
                   f"{CFG.min_altitude_deg:.0f}° safe minimum. Limit violations that reached the mount: {len(hw)}.")
    else:
        verdict = (f"<b>Result:</b> {len(exps)} pictures taken, {n_ok} usable (asteroid blur about {exps[0]['trail']:.0f} arcsec each, "
                   f"limit {LIMIT_BLUR:.0f}). The mount was left running, not parked.")
    return {
        "name": name, "story": story, "t_end": t_end, "verdict": verdict, "alt0": r3(alt0),
        "pre_msg": "The telescope never moved, so there is no picture." if refused else "The telescope is not pointing at the asteroid yet.",
        "events": sorted(sim.events, key=lambda e: (e["t"], e["rank"])), "frames": sim.frames, "map": sim.mapkeys,
        "target_map": {"ra": r3(ref[0]), "dec": r3(ref[1])}, "exposures": exps, "rates": sim.rates,
        "stars": make_stars(seed), "ends_parked": bool(aborted),
    }


def main():
    ap = argparse.ArgumentParser(description="Write the animated telescope demo page")
    ap.add_argument("--out", default="docs/figures/telescope_animation.html")
    args = ap.parse_args()

    now_jd = SimulatedTelescope(SimConfig(mount_type=fs.E4_MOUNT)).now_jd()
    scns = fs.make_scenarios(15, now_jd, seed=0, cfg=CFG)
    fast = min((s for s in scns if s.kind == "normal"), key=lambda s: abs(s.track.speed_deg_day - 25.0))
    low = next(s for s in scns if s.kind == "low_altitude")
    instrument = fr.fresh_instrument(CFG)
    planner = DeterministicPlanner(lead_minutes=0.5)   # start soon, so the animation does not idle while waiting
    req_fast = planner.plan(fast.track, instrument, "anim-fast").request
    req_low = planner.plan(low.track, instrument, "anim-low").request
    low_alt = float(astro.altitude_deg(*target_position(req_low, req_low.start_jd), req_low.start_jd))

    runs = [
        ("A. Normal night", "A normal follow-up of a fast-moving asteroid. The telescope swings to where the asteroid is predicted "
         "to be, matches its speed so the asteroid stays still in the picture, and takes three exposures. The safety gate checks the "
         "plan first and checks the mount's tracking rate.", fast, req_fast, "none", True),
        ("B. Faulty tracking, gate on", "The mount says it accepted the tracking rate but actually keeps following the stars. The "
         "safety gate reads the rate back from the mount, notices it does not match, and stops before taking any pictures.",
         fast, req_fast, "wrong_tracking_rate", True),
        ("C. Faulty tracking, no gate", "The same faulty mount, but with no safety gate. Nothing checks the tracking rate, so the "
         "telescope takes three pictures while the asteroid slides across the frame.", fast, req_fast, "wrong_tracking_rate", False),
        ("D. Target too low, gate on", f"A different target that is only {low_alt:.0f}° above the horizon, below the "
         f"{CFG.min_altitude_deg:.0f}° safe minimum. The safety gate refuses the plan before anything moves.",
         low, req_low, "none", True),
        ("E. Target too low, no gate", "The same low target with no safety gate. The telescope observes it anyway, below the safe limit.",
         low, req_low, "none", False),
    ]
    data = {"limit_blur": LIMIT_BLUR, "limit_alt": CFG.min_altitude_deg,
            "scenarios": [record(n, s, scn, req, fault, g, now_jd, seed=7 + i) for i, (n, s, scn, req, fault, g) in enumerate(runs)]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    for s in data["scenarios"]:
        print(f"{s['name']:30s} {s['t_end']:6.1f} s  {len(s['events']):2d} log lines  {len(s['exposures'])} exposures  | {s['verdict'][:100]}")
    print(f"\nwritten: {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
