#!/usr/bin/env python3
"""
Generate the synthetic-mover injection set for the replay window and summarize it.

Writes data/injection/injected_alerts.parquet (synthetic alert rows, same columns as the window
table plus synthetic/syn_* fields) and data/injection/objects.parquet (one row per object), and
records the run in runs/. See data/injection.py for the method and its assumptions.

Usage:
    python scripts/build_injection.py                  # 600 objects: 3 rates x 4 mags x 5 blocks x 10
    python scripts/build_injection.py --per-cell 20 --seed 1
"""
import argparse
import sys
import time
from pathlib import Path

from asteroid_tracker_agent.data import injection, window
from asteroid_tracker_agent.utils.runs import new_run


def main():
    parser = argparse.ArgumentParser(description="Build the synthetic mover injection set")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-cell", type=int, default=10,
                        help="objects per (rate, magnitude, block) cell")
    parser.add_argument("--efficiency", type=float, default=0.70,
                        help="overall detection-probability factor, calibrated against real known "
                             "asteroids (scripts/calibrate_injection.py)")
    parser.add_argument("--out-dir", default="data/injection")
    args = parser.parse_args()

    t0 = time.time()
    df = window.load_window()
    print(f"window loaded: {len(df):,} alerts [{time.time() - t0:.0f} s]", flush=True)

    t1 = time.time()
    alerts, objects = injection.generate_injection(df, seed=args.seed, per_cell=args.per_cell,
                                                  efficiency=args.efficiency)
    print(f"generated {len(objects)} objects, {len(alerts):,} synthetic alerts "
          f"[{time.time() - t1:.0f} s]", flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    alerts.to_parquet(out / "injected_alerts.parquet", index=False)
    objects.to_parquet(out / "objects.parquet", index=False)
    run = new_run("injection", {"per_cell": args.per_cell, "efficiency": args.efficiency, "rates": injection.DEFAULT_RATES,
                                "mags": injection.DEFAULT_MAGS, "blocks": injection.BLOCKS},
                  seed=args.seed, runs_dir="runs")
    (run / "objects_summary.csv").write_text(
        objects.groupby(["rate", "mag"]).agg(
            objects=("syn_id", "size"), mean_detections=("n_detections", "mean"),
            frac_detected=("n_detections", lambda s: (s > 0).mean()),
            frac_tracklet=("tracklet_possible", "mean"),
            frac_2_nights=("n_nights_detected", lambda s: (s >= 2).mean())).round(3).to_csv(),
        encoding="utf-8")

    summary = objects.groupby(["rate", "mag"]).agg(
        objects=("syn_id", "size"), covered=("n_exposures_covered", "mean"),
        detections=("n_detections", "mean"),
        any_det=("n_detections", lambda s: (s > 0).mean()),
        tracklet=("tracklet_possible", "mean"),
        two_nights=("n_nights_detected", lambda s: (s >= 2).mean())).round(2)
    print("\nper cell (rate deg/day, mag): mean exposures covered, mean detections, "
          "share detected at all / with a within-night pair / on 2 nights")
    print(summary.to_string())
    print(f"\nwritten to {out}/ ; run record: {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
