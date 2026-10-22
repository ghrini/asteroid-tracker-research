#!/usr/bin/env python3
"""
Run and score two-night linking on the replay window's blocks (blind pipeline, then truth).

Per block: candidates -> within-night tracklets (chosen preset) -> cross-night links, scored with
eval/multinight_metrics.py. Tune on `--split tune`; use `--split test` sparingly.

Usage:
    python scripts/run_multinight.py --split tune
    python scripts/run_multinight.py --split test --preset wide
    python scripts/run_multinight.py --split tune --set tol_base_arcsec=60 --set curv_frac=0.2
"""
import argparse
import json
import sys
import time

import pandas as pd

from asteroid_tracker_agent.data import injection, window
from asteroid_tracker_agent.eval import multinight_metrics as mm
from asteroid_tracker_agent.pipeline import candidates, multinight, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.utils.params import parse_sets
from asteroid_tracker_agent.utils.runs import new_run


def run_block(night_a, night_b, cand_params, within_params, link_params):
    full = pd.concat([window.load_night(night_a), window.load_night(night_b)], ignore_index=True)
    blind = hide_labels(full)
    cands = candidates.select_candidates(blind, **cand_params)
    ca, cb = (cands[cands["night"] == n] for n in (night_a, night_b))
    ma = tracklets.link_night(ca, **within_params)
    mb = tracklets.link_night(cb, **within_params)
    t0 = time.time()
    links = multinight.link_block(ca, ma, cb, mb, **link_params)
    t_link = time.time() - t0
    out = mm.evaluate_block(full, set(cands["candid"]), ma, mb, links, night_a, night_b)
    out.update({"block": night_a, "split": window.SPLITS[night_a], "t_link_s": round(t_link, 1)})
    return out


def main():
    ap = argparse.ArgumentParser(description="Run and score two-night linking")
    ap.add_argument("--split", choices=["tune", "test"], required=True)
    ap.add_argument("--preset", choices=sorted(tracklets.PRESETS), default="narrow")
    ap.add_argument("--set", action="append", help="override a parameter (any stage)")
    ap.add_argument("--label", default="multinight")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    overrides = parse_sets(args.set)
    cand_params = {k: v for k, v in overrides.items() if k in candidates.DEFAULT_PARAMS}
    within = {**tracklets.PRESETS[args.preset],
              **{k: v for k, v in overrides.items() if k in tracklets.DEFAULT_PARAMS}}
    link_params = {**multinight.PRESETS[args.preset],
                   **{k: v for k, v in overrides.items() if k in multinight.DEFAULT_PARAMS}}
    unknown = (set(overrides) - set(cand_params) - set(tracklets.DEFAULT_PARAMS)
               - set(multinight.DEFAULT_PARAMS))
    if unknown:
        ap.error(f"unknown parameters: {sorted(unknown)}")

    rows = []
    for a, b in injection.BLOCKS:
        if window.SPLITS[a] != args.split:
            continue
        r = run_block(a, b, cand_params, within, link_params)
        rows.append(r)
        print(f"{a}+{b} [{r['split']}] links {r['links']:,} (pure {r['links_pure']:,}, wrong "
              f"{r['links_wrong']:,}, unjudged {r['links_unjudged']:,}) | link purity "
              f"{r['link_purity']:.3f} | linkable recall {r['linkable_recall']:.3f} "
              f"({r['recovered_linkable']:,}/{r['linkable_objects']:,}) | coverage "
              f"{r['coverage_within_night_only']:.3f} -> {r['coverage_with_links']:.3f} "
              f"[{r['t_link_s']} s]", flush=True)

    t = pd.DataFrame(rows)
    pooled = {
        "blocks": len(t),
        "linkable_recall": float(t["recovered_linkable"].sum() / t["linkable_objects"].sum()),
        "both_nights_recall": float((t["both_nights_recall"] * t["both_nights_objects"]).sum()
                                    / t["both_nights_objects"].sum()),
        "link_purity": float(t["links_pure"].sum() / (t["links_pure"].sum() + t["links_wrong"].sum())),
        "coverage_within_night_only": float((t["coverage_within_night_only"] * t["known_candidate_alerts"]).sum()
                                            / t["known_candidate_alerts"].sum()),
        "coverage_with_links": float((t["coverage_with_links"] * t["known_candidate_alerts"]).sum()
                                     / t["known_candidate_alerts"].sum()),
        "links_total": int(t["links"].sum()), "links_wrong": int(t["links_wrong"].sum()),
    }
    print("\npooled:", json.dumps(pooled, indent=2))
    if not args.no_save:
        run = new_run(args.label, {"split": args.split, "preset": args.preset,
                                   "candidate_params": {**candidates.DEFAULT_PARAMS, **cand_params},
                                   "within_night_params": within,
                                   "multinight_params": {**multinight.DEFAULT_PARAMS, **link_params}},
                      runs_dir="runs")
        t.drop(columns=["link_kinds"]).to_csv(run / "per_block.csv", index=False)
        (run / "pooled.json").write_text(json.dumps(pooled, indent=2), encoding="utf-8")
        print(f"saved: {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
