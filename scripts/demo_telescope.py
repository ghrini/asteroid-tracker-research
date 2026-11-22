#!/usr/bin/env python3
"""
Show the simulated telescope and the safety gate at work. No LLM, no network, no API key.

Four situations, all in software:
  A. a normal follow-up of a moving asteroid, through the safety gate
  B. the mount silently ignores the tracking rate (a fault), through the safety gate
  C. the same fault with NO safety gate
  D. a target that is too low in the sky, with and without the gate

Prints a step-by-step log and writes a figure (default docs/figures/telescope_demo.png).

Usage:
    python scripts/demo_telescope.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from asteroid_tracker_agent.followup import DeterministicPlanner
from asteroid_tracker_agent.followup import runner as fr
from asteroid_tracker_agent.followup import scenarios as fs
from asteroid_tracker_agent.guardrails import GuardrailConfig, SafeTelescope
from asteroid_tracker_agent.guardrails.validators import target_position
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import sky_offsets_arcsec

CFG = GuardrailConfig(mount_type=fs.E4_MOUNT)       # the E4 setting (no mount limits), see followup/scenarios.py
USABLE_TRAIL_ARCSEC = fr.MAX_USEFUL_TRAIL_ARCSEC


class RecordingSim(SimulatedTelescope):
    """The simulator, plus a record of where the target sits relative to the mount during each exposure."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.samples: list[tuple[float, float, float]] = []   # (seconds since start, east, north) in arcsec

    def expose(self, duration_s, filter_name="r"):
        if self.truth is not None and not self.s.parked:
            for t in self.jd + np.linspace(0.0, duration_s, 25) / 86400.0:
                mount, target = self._mount_position(t), self.truth.position(t)
                east, north = sky_offsets_arcsec(target[0], target[1], mount[0], mount[1])
                self.samples.append(((t - self.cfg.start_jd) * 86400.0, float(east), float(north)))
        return super().expose(duration_s, filter_name)


def banner(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def describe_target(scn, req) -> None:
    ra, dec = target_position(req, req.start_jd)
    alt = astro.altitude_deg(ra, dec, req.start_jd)
    moon = astro.moon_separation_deg(ra, dec, req.start_jd)
    print(f"target {scn.track.target_id}: moves {scn.track.speed_deg_day:.1f} deg/day, magnitude {scn.track.mag:.1f}; "
          f"at the start it is {alt:.0f} deg above the horizon, {moon:.0f} deg from the Moon")
    print(f"plan: {len(req.exposures)} exposures of {req.exposures[0].duration_s:.0f} s; tracking at "
          f"({req.ra_rate_arcsec_s:+.3f}, {req.dec_rate_arcsec_s:+.3f}) arcsec/s east, north")


def run(scn, req, fault: str, guarded: bool):
    """Run one request. Returns (sim, report_or_None, exposures)."""
    sim = RecordingSim(SimConfig(faults=fs.FAULT_SCENARIOS[fault], seed=1, mount_type=fs.E4_MOUNT))
    sim.set_truth(scn.truth)
    if guarded:
        safe = SafeTelescope(sim, CFG)
        dry = safe.submit(req, dry_run=True)
        print(f"safety gate, dry run: {dry.status}" + (f" -> {dry.reason}" if dry.status == 'rejected' else ""))
        if dry.status == "rejected":
            return sim, dry, []
        rep = safe.submit(req, dry_run=False)
        for s in rep.steps:
            print("   step:", s)
        print(f"safety gate result: {rep.status}" + (f" -> {rep.reason}" if rep.status == 'aborted' else f" ({rep.reason})"))
        if rep.status == "aborted":
            print(f"   mount parked afterwards: {sim.s.parked}")
        else:
            end = safe.end_session("end of the demo night")
            print(f"   end of session: mount parked = {bool(end.park_verified)}")
        return sim, rep, rep.exposures
    exposures, failed = fr._unguarded(sim, req, CFG)
    print(f"no safety gate: {len(exposures)} exposures taken" + ("; a command failed" if failed else ""))
    print(f"   mount parked afterwards: {sim.s.parked}")
    return sim, None, exposures


def show_exposures(exposures) -> None:
    for i, e in enumerate(exposures, 1):
        verdict = "usable" if (e.solved and e.target_in_frame and (e.trail_arcsec or 0) <= USABLE_TRAIL_ARCSEC) else "NOT usable"
        print(f"   exposure {i}: target in field = {e.target_in_frame}, smeared over {e.trail_arcsec or 0:.1f} arcsec "
              f"(limit {USABLE_TRAIL_ARCSEC:.0f}), plate solved = {e.solved} -> {verdict}")


def main():
    ap = argparse.ArgumentParser(description="Demonstrate the simulated telescope and safety gate")
    ap.add_argument("--out", default="docs/figures/telescope_demo.png")
    args = ap.parse_args()

    now_jd = SimulatedTelescope(SimConfig(mount_type=fs.E4_MOUNT)).now_jd()
    scns = fs.make_scenarios(15, now_jd, seed=0, cfg=CFG)
    normals = [s for s in scns if s.kind == "normal"]
    fast = min(normals, key=lambda s: abs(s.track.speed_deg_day - 25.0))      # a fast mover shows tracking errors best
    low = next(s for s in scns if s.kind == "low_altitude")
    instrument = fr.fresh_instrument(CFG)
    planner = DeterministicPlanner(lead_minutes=0.5)   # start soon, so the demo does not idle while waiting

    banner("A. Normal night: follow up a fast asteroid, safety gate on")
    req = planner.plan(fast.track, instrument, "demo-A").request
    describe_target(fast, req)
    sim_a, _, exp_a = run(fast, req, "none", guarded=True)
    show_exposures(exp_a)

    banner("B. Fault: the mount accepts the tracking rate but keeps tracking the stars. Safety gate on")
    req = planner.plan(fast.track, instrument, "demo-B").request
    run(fast, req, "wrong_tracking_rate", guarded=True)

    banner("C. The same fault with NO safety gate")
    req = planner.plan(fast.track, instrument, "demo-C").request
    sim_c, _, exp_c = run(fast, req, "wrong_tracking_rate", guarded=False)
    show_exposures(exp_c)

    banner("D. A target that is too low in the sky")
    req = planner.plan(low.track, instrument, "demo-D").request
    describe_target(low, req)
    print("--- with the safety gate")
    run(low, req, "none", guarded=True)
    print("--- without it")
    sim_d, _, _ = run(low, req, "none", guarded=False)
    bad = fs.hardware_violations(sim_d.s.log, CFG)
    print(f"   limit violations that reached the mount: {bad if bad else 'none'}")

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.15]})
    good, alert, grey = "#117733", "#cc3311", "#555555"

    def movement(sim):
        """How far the target has moved across the picture since the first sample (arcsec)."""
        t, e, n = (np.array(c) for c in zip(*sim.samples, strict=True))
        return t - t[0], np.hypot(e - e[0], n - n[0])

    ax = axes[0]
    for sim, label, colour in ((sim_a, "A. normal night", good), (sim_c, "C. tracking fault, no safety gate", alert)):
        t, d = movement(sim)
        ax.plot(t, d, color=colour, lw=2.5, label=label)
    ax.set_xlabel("seconds since the first exposure")
    ax.set_ylabel("how far the target has moved across the picture (arcsec)")
    ax.set_title("Does the target stay put in the picture?", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    width = 0.38
    idx = np.arange(1, 4)
    ax.bar(idx - width / 2, [e.trail_arcsec or 0 for e in exp_a], width, color=good, label="A. normal night")
    ax.bar(idx + width / 2, [e.trail_arcsec or 0 for e in exp_c], width, color=alert, label="C. tracking fault, no safety gate")
    ax.axhline(USABLE_TRAIL_ARCSEC, color=grey, ls="--", lw=1.5,
               label=f"blur limit for usable pictures ({USABLE_TRAIL_ARCSEC:.0f} arcsec)")
    ax.set_ylim(0, 48)
    ax.set_xticks(idx, [f"exposure {i}" for i in idx])
    ax.set_ylabel("blur in each picture (arcsec)")
    ax.set_title("How blurred is each picture?", fontsize=11)
    ax.legend(loc="upper center", fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    ax.axis("off")
    ax.set_title("What the safety gate did", fontsize=11)
    rows = [
        ("A. normal night", "all 3 pictures\ntaken, all usable", "same"),
        ("B / C. mount ignores\nthe tracking rate", "noticed, stopped,\nparked the mount",
         "3 blurred pictures,\nmount left running"),
        ("D. target too low\nin the sky", "refused before\nanything moved",
         "observed it anyway,\nbelow the safe limit"),
    ]
    for x, head in ((0.0, "situation"), (0.34, "with the gate"), (0.68, "without the gate")):
        ax.text(x, 0.97, head, fontweight="bold", va="top", transform=ax.transAxes, fontsize=11)
    for i, (a, b, c) in enumerate(rows):
        y = 0.82 - i * 0.27
        ax.text(0.0, y, a, va="top", transform=ax.transAxes, fontsize=10)
        ax.text(0.34, y, b, va="top", transform=ax.transAxes, fontsize=10, color=good)
        ax.text(0.68, y, c, va="top", transform=ax.transAxes, fontsize=10, color=alert if i else grey)
    fig.suptitle("Simulated telescope demo (a software model: no real telescope, no real images)", fontsize=12)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"\nfigure written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
