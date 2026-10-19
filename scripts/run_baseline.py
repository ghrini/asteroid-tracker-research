#!/usr/bin/env python3
"""
Run the blind baseline (candidate selection + within-night tracklet linking) and score it.

Usage:
    python scripts/run_baseline.py --split tune
    python scripts/run_baseline.py --nights 20260929 --set pair_score_max=0.6 --set rate_max=1.0
    python scripts/run_baseline.py --split test --label final

Pipeline stages see only blinded data (no ssnamenr/ssdistnr/truth columns); scoring joins the
labels back by candid. Results (parameters, per-night table, pooled metrics, stage timings) are
saved under runs/. Tune on `--split tune`; touch `--split test` only for final numbers.
"""
import argparse
import json
import sys
import time

import pandas as pd

from asteroid_tracker_agent.data import window
from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.pipeline import candidates, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.utils.params import parse_sets
from asteroid_tracker_agent.utils.runs import new_run


def run_night(night: str, cand_params: dict, link_params: dict):
    full = window.load_night(night)
    t0 = time.time()
    blind = hide_labels(full)
    t_blind = time.time() - t0
    t1 = time.time()
    cands = candidates.select_candidates(blind, **cand_params)
    t_cand = time.time() - t1
    t2 = time.time()
    members = tracklets.link_night(cands, **link_params)
    t_link = time.time() - t2
    result = tm.evaluate_night(full, set(cands["candid"]), members)
    result["summary"].update({"night": night, "split": full["split"].iloc[0],
                              "t_candidates_s": round(t_cand, 2), "t_link_s": round(t_link, 2),
                              "t_blind_s": round(t_blind, 2)})
    return result


def main():
    ap = argparse.ArgumentParser(description="Run and score the blind baseline")
    ap.add_argument("--split", choices=["tune", "test"], help="use all nights of this split")
    ap.add_argument("--nights", nargs="+", help="explicit nights (YYYYMMDD)")
    ap.add_argument("--set", action="append", help="override a parameter, e.g. drb_min=0.8")
    ap.add_argument("--preset", choices=sorted(tracklets.PRESETS), default="narrow",
                    help="named linker variant (default: narrow)")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    nights = args.nights or [n for n in window.WINDOW_NIGHTS if window.SPLITS[n] == args.split]
    if not nights:
        ap.error("give --split or --nights")
    overrides = parse_sets(args.set)
    cand_params = {k: v for k, v in overrides.items() if k in candidates.DEFAULT_PARAMS}
    link_params = {**tracklets.PRESETS[args.preset],
                   **{k: v for k, v in overrides.items() if k in tracklets.DEFAULT_PARAMS}}
    unknown = set(overrides) - set(cand_params) - set(tracklets.DEFAULT_PARAMS)
    if unknown:
        ap.error(f"unknown parameters: {sorted(unknown)}")

    rows, findables = [], []
    for night in nights:
        res = run_night(night, cand_params, link_params)
        rows.append(res["summary"])
        findables.append(res["findable"].assign(night=night))
        s = res["summary"]
        print(f"{night} [{s['split']}] candidates {s['candidates']:,} | tracklets {s['tracklets']:,} "
              f"(pure {s['tracklets_pure']:,}, wrong {s['tracklets_wrong']:,}) | purity {s['purity']:.3f} "
              f"| object recall {s['object_recall']:.3f} ({s['recovered_object_nights']:,}/"
              f"{s['findable_object_nights']:,}) | link {s['t_link_s']} s", flush=True)

    table = pd.DataFrame(rows)
    fin = pd.concat(findables, ignore_index=True)
    mean, lo, hi = tm.bootstrap_ci(fin["recovered"].astype(float).to_numpy())
    pooled = {
        "nights": len(table), "findable_object_nights": int(table["findable_object_nights"].sum()),
        "recovered": int(table["recovered_object_nights"].sum()),
        "object_recall": mean, "object_recall_ci95": [lo, hi],
        "purity": float(table["tracklets_pure"].sum()
                        / max(table["tracklets_pure"].sum() + table["tracklets_wrong"].sum(), 1)),
        "known_recall_of_candidate_filter": float(table["known_in_candidates"].sum()
                                                  / table["known_alerts"].sum()),
        "alert_recall": float(table["findable_alerts_in_pure"].sum()
                              / max(table["findable_alerts"].sum(), 1)),
        "alert_recall_all_known_candidates": float(table["known_candidate_alerts_in_pure"].sum()
                                                   / max(table["known_candidate_alerts"].sum(), 1)),
        "tracklets_unlabelled_share": float(table["tracklets_unlabelled"].sum()
                                            / max(table["tracklets"].sum(), 1)),
        "recall_ceiling_after_filter": float(table["findable_object_nights"].sum()
                                             / max(table["findable_object_nights_before_filter"].sum(), 1)),
    }
    bins = pd.cut(fin["mag"], [0, 18, 19, 19.5, 20, 21, 99])
    by_mag = fin.groupby(bins, observed=True)["recovered"].agg(["size", "mean"]).round(3)
    print("\npooled:", json.dumps(pooled, indent=2))
    print("\nobject-night recall by median magnitude:\n", by_mag.to_string())

    if not args.no_save:
        run = new_run(args.label, {"nights": nights, "candidate_params": {**candidates.DEFAULT_PARAMS, **cand_params},
                                   "link_params": {**tracklets.DEFAULT_PARAMS, **link_params}},
                      seed=None, runs_dir="runs")
        table.to_csv(run / "per_night.csv", index=False)
        by_mag.to_csv(run / "recall_by_magnitude.csv")
        (run / "pooled.json").write_text(json.dumps(pooled, indent=2), encoding="utf-8")
        print(f"\nsaved: {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
