#!/usr/bin/env python3
"""
One-at-a-time parameter sweep of the blind baseline on the TUNE nights only.

For each parameter, vary it around the defaults (others fixed) and report pooled object recall,
purity, all-known-alert recall and wrong tracklets. The test split is refused on purpose: tune on
`tune`, freeze, then run scripts/run_baseline.py --split test once.

Usage:
    python scripts/tune_baseline.py
    python scripts/tune_baseline.py --sweep dt_max=240,300,360 --sweep rate_max=1.0,1.5,3.0
"""
import argparse
import sys
import time

import pandas as pd

from asteroid_tracker_agent.data import window
from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.pipeline import candidates, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.utils.runs import new_run

DEFAULT_SWEEPS = {
    "dt_max": [240.0, 300.0, 360.0],
    "dt_min": [5.0, 10.0, 20.0],
    "rate_max": [1.0, 1.5, 3.0],
    "pair_score_max": [0.6, 0.9, 1.2],
    "n_sigma": [2.0, 3.0, 4.0],
    "drb_min": [0.3, 0.5, 0.8],
}


def evaluate(nights_data, cand_params, link_params):
    rows = []
    for full, blind in nights_data.values():
        cands = candidates.select_candidates(blind, **cand_params)
        members = tracklets.link_night(cands, **link_params)
        rows.append(tm.evaluate_night(full, set(cands["candid"]), members)["summary"])
    t = pd.DataFrame(rows)
    pure, wrong = t["tracklets_pure"].sum(), t["tracklets_wrong"].sum()
    return {
        "object_recall": t["recovered_object_nights"].sum() / t["findable_object_nights"].sum(),
        "purity": pure / (pure + wrong), "wrong": int(wrong),
        "alert_recall_all": t["known_candidate_alerts_in_pure"].sum() / t["known_candidate_alerts"].sum(),
        "ceiling": t["findable_object_nights"].sum() / t["findable_object_nights_before_filter"].sum(),
        "tracklets": int(t["tracklets"].sum()),
    }


def main():
    ap = argparse.ArgumentParser(description="Tune the baseline on the tune nights")
    ap.add_argument("--sweep", action="append", help="param=v1,v2,v3 (repeatable); default: built-in")
    args = ap.parse_args()
    sweeps = DEFAULT_SWEEPS
    if args.sweep:
        sweeps = {k: [float(x) for x in v.split(",")]
                  for k, v in (s.split("=", 1) for s in args.sweep)}

    nights = [n for n in window.WINDOW_NIGHTS if window.SPLITS[n] == "tune"]
    nights_data = {}
    for n in nights:
        full = window.load_night(n)
        nights_data[n] = (full, hide_labels(full))

    rows = []
    base = evaluate(nights_data, {}, {})
    rows.append({"param": "(defaults)", "value": "", **base})
    print(f"defaults: {base}", flush=True)
    for name, values in sweeps.items():
        for v in values:
            t0 = time.time()
            cand_p = {name: v} if name in candidates.DEFAULT_PARAMS else {}
            link_p = {name: v} if name in tracklets.DEFAULT_PARAMS else {}
            if not cand_p and not link_p:
                sys.exit(f"unknown parameter {name}")
            res = evaluate(nights_data, cand_p, link_p)
            rows.append({"param": name, "value": v, **res})
            print(f"{name}={v:<6} recall {res['object_recall']:.4f}  purity {res['purity']:.4f}  "
                  f"wrong {res['wrong']:5d}  alerts-all {res['alert_recall_all']:.4f} "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    table = pd.DataFrame(rows)
    run = new_run("tune-baseline", {"nights": nights, "sweeps": sweeps}, runs_dir="runs")
    table.to_csv(run / "sweep.csv", index=False)
    print(f"\nsaved {run / 'sweep.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
