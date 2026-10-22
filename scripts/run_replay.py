#!/usr/bin/env python3
"""
Replay one night as a stream and report latency (see pipeline/replay.py for definitions).

Usage:
    python scripts/run_replay.py --night 20260929
    python scripts/run_replay.py --night 20260929 --update-minutes 1 --alert-delay 10 --preset wide

Latency is reported in minutes: intrinsic (first to second exposure, set by the survey cadence),
after-second (second exposure to a pure tracklet appearing) and total. Alerts are assumed to arrive
--alert-delay minutes after the exposure (default 0); real delays add to every number.
"""
import argparse
import json
import sys

from asteroid_tracker_agent.data import window
from asteroid_tracker_agent.pipeline import replay, tracklets
from asteroid_tracker_agent.utils.runs import new_run


def q(s, qs=(0.5, 0.9, 0.99)):
    return {f"p{int(x * 100)}": round(float(s.quantile(x)), 1) for x in qs}


def main():
    ap = argparse.ArgumentParser(description="Replay a night as a stream and measure latency")
    ap.add_argument("--night", required=True)
    ap.add_argument("--update-minutes", type=float, default=15.0)
    ap.add_argument("--alert-delay", type=float, default=0.0, help="minutes between exposure and alert arrival")
    ap.add_argument("--preset", choices=sorted(tracklets.PRESETS), default="narrow")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    full = window.load_night(args.night)
    updates, ready = replay.replay_night(full, args.update_minutes, args.alert_delay,
                                         link_params=tracklets.PRESETS[args.preset])
    done = ready.dropna(subset=["t_ready"])
    summary = {
        "night": args.night, "update_minutes": args.update_minutes, "alert_delay_min": args.alert_delay,
        "preset": args.preset, "updates": len(updates),
        "compute_s_per_update": q(updates["compute_s"]),
        "objects_with_2_exposures": len(ready), "objects_ready": len(done),
        "share_ready": round(len(done) / max(len(ready), 1), 4),
        "intrinsic_min": q(ready["intrinsic_min"]),
        "after_second_min": q(done["after_second_min"]),
        "total_min": q(done["total_min"]),
    }
    print(json.dumps(summary, indent=2))
    if not args.no_save:
        run = new_run("replay", {"night": args.night, "update_minutes": args.update_minutes,
                                 "alert_delay_min": args.alert_delay, "preset": args.preset},
                      runs_dir="runs")
        updates.to_csv(run / "updates.csv", index=False)
        ready.to_csv(run / "ready.csv", index=False)
        (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"saved: {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
