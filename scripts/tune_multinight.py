#!/usr/bin/env python3
"""
One-at-a-time sweep of the two-night linker's tolerances on the TUNE blocks only.

Within-night tracklets are computed once per block and cached; only the cross-night step is
re-run. The test split is refused on purpose.

Usage:
    python scripts/tune_multinight.py
    python scripts/tune_multinight.py --preset wide --sweep tol_base_arcsec=20,40,80
"""
import argparse
import sys
import time

import pandas as pd

from asteroid_tracker_agent.data import injection, window
from asteroid_tracker_agent.eval import multinight_metrics as mm
from asteroid_tracker_agent.pipeline import candidates, multinight, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.utils.runs import new_run

DEFAULT_SWEEPS = {
    "tol_base_arcsec": [20.0, 40.0, 80.0],
    "curv_frac": [0.05, 0.15, 0.30],
    "n_sigma": [2.0, 3.0, 4.0],
    "v_tol_frac": [0.2, 0.35, 0.6],
    "v_tol_base": [30.0, 60.0, 120.0],
}


def prepare(preset):
    blocks = []
    for a, b in injection.BLOCKS:
        if window.SPLITS[a] != "tune":
            continue
        full = pd.concat([window.load_night(a), window.load_night(b)], ignore_index=True)
        cands = candidates.select_candidates(hide_labels(full))
        ca, cb = (cands[cands["night"] == n] for n in (a, b))
        within = tracklets.PRESETS[preset]
        blocks.append((a, b, full, set(cands["candid"]), ca, tracklets.link_night(ca, **within),
                       cb, tracklets.link_night(cb, **within)))
    return blocks


def evaluate(blocks, params):
    rows = []
    for a, b, full, cset, ca, ma, cb, mb in blocks:
        links = multinight.link_block(ca, ma, cb, mb, **params)
        rows.append(mm.evaluate_block(full, cset, ma, mb, links, a, b))
    t = pd.DataFrame(rows)
    return {
        "linkable_recall": t["recovered_linkable"].sum() / t["linkable_objects"].sum(),
        "link_purity": t["links_pure"].sum() / (t["links_pure"].sum() + t["links_wrong"].sum()),
        "wrong": int(t["links_wrong"].sum()), "links": int(t["links"].sum()),
        "coverage": float((t["coverage_with_links"] * t["known_candidate_alerts"]).sum()
                          / t["known_candidate_alerts"].sum()),
    }


def main():
    ap = argparse.ArgumentParser(description="Tune two-night linking on the tune blocks")
    ap.add_argument("--preset", choices=sorted(tracklets.PRESETS), default="narrow")
    ap.add_argument("--sweep", action="append", help="param=v1,v2,v3 (repeatable)")
    args = ap.parse_args()
    sweeps = DEFAULT_SWEEPS
    if args.sweep:
        sweeps = {k: [float(x) for x in v.split(",")]
                  for k, v in (s.split("=", 1) for s in args.sweep)}
    blocks = prepare(args.preset)
    base = multinight.PRESETS[args.preset]
    rows = [{"param": "(preset)", "value": args.preset, **evaluate(blocks, base)}]
    print(f"defaults: {rows[0]}", flush=True)
    for name, values in sweeps.items():
        if name not in multinight.DEFAULT_PARAMS:
            sys.exit(f"unknown parameter {name}")
        for v in values:
            t0 = time.time()
            res = evaluate(blocks, {**base, name: v})
            rows.append({"param": name, "value": v, **res})
            print(f"{name}={v:<6} recall {res['linkable_recall']:.4f}  purity {res['link_purity']:.4f}  "
                  f"wrong {res['wrong']:4d}  coverage {res['coverage']:.4f} [{time.time() - t0:.0f} s]",
                  flush=True)
    run = new_run("tune-multinight", {"preset": args.preset, "sweeps": sweeps}, runs_dir="runs")
    pd.DataFrame(rows).to_csv(run / "sweep.csv", index=False)
    print(f"saved {run / 'sweep.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
