#!/usr/bin/env python3
"""
E2: how well does the frozen blind baseline recover synthetic movers injected into the real alert
stream, by speed and brightness?

Synthetic alerts are added to each night's real alerts, the blind pipeline runs on the mix, and a
synthetic object-night counts as recovered if a pure tracklet contains at least 2 of its alerts.
The denominator is object-nights where the object produced alerts from at least 2 different
exposures that passed the candidate filter ("findable"), so this measures linking given detection;
it says nothing about ZTF's own sensitivity (see data/injection.py for the detection model).

Usage:
    python scripts/run_injection_eval.py --per-cell 100
    python scripts/run_injection_eval.py --per-cell 100 --split test
"""
import argparse
import sys

import pandas as pd

from asteroid_tracker_agent.data import injection, window
from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.pipeline import candidates, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.utils.params import parse_sets
from asteroid_tracker_agent.utils.runs import new_run


def mix_night(real: pd.DataFrame, syn: pd.DataFrame) -> pd.DataFrame:
    """Real night plus that night's synthetic alerts; synthetic objects are labelled SYN<id>."""
    both = injection.with_injection(real, syn)
    s = both["synthetic"].astype(bool)
    both.loc[s, "truth_known"] = True
    both.loc[s, "truth_name"] = "SYN" + both.loc[s, "syn_id"].astype(int).astype(str)
    both["truth_known"] = both["truth_known"].astype(bool)
    return both


def main():
    ap = argparse.ArgumentParser(description="E2: injection recovery of the frozen baseline")
    ap.add_argument("--per-cell", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--efficiency", type=float, default=0.70)
    ap.add_argument("--split", choices=["tune", "test", "both"], default="both")
    ap.add_argument("--set", action="append", help="override a pipeline parameter, e.g. rate_max=3.0")
    ap.add_argument("--preset", choices=sorted(tracklets.PRESETS), default="narrow",
                    help="named linker variant (default: narrow)")
    ap.add_argument("--label", default="E2-injection")
    args = ap.parse_args()

    overrides = parse_sets(args.set)
    cand_params = {k: v for k, v in overrides.items() if k in candidates.DEFAULT_PARAMS}
    link_params = {**tracklets.PRESETS[args.preset],
                   **{k: v for k, v in overrides.items() if k in tracklets.DEFAULT_PARAMS}}
    if set(overrides) - set(cand_params) - set(tracklets.DEFAULT_PARAMS):
        ap.error("unknown parameter in --set")
    nights = [n for n in window.WINDOW_NIGHTS if args.split == "both" or window.SPLITS[n] == args.split]
    real_all = window.load_window()
    syn_alerts, syn_objects = injection.generate_injection(
        real_all, seed=args.seed, per_cell=args.per_cell, efficiency=args.efficiency)
    print(f"{len(syn_objects)} synthetic objects, {len(syn_alerts):,} synthetic alerts", flush=True)

    findable_rows = []
    for night in nights:
        real = real_all[real_all["night"] == night].reset_index(drop=True)
        mixed = mix_night(real, syn_alerts[syn_alerts["night"] == night])
        blind = hide_labels(mixed)
        cands = candidates.select_candidates(blind, **cand_params)
        members = tracklets.link_night(cands, **link_params)
        res = tm.evaluate_night(mixed, set(cands["candid"]), members)
        f = res["findable"]
        f = f[f["truth_name"].str.startswith("SYN")].copy()
        f["night"] = night
        findable_rows.append(f)
        print(f"{night}: synthetic findable object-nights {len(f):,}, recovered {int(f['recovered'].sum()):,}",
              flush=True)

    fin = pd.concat(findable_rows, ignore_index=True)
    fin["syn_id"] = fin["truth_name"].str[3:].astype(int)
    objs = syn_objects[["syn_id", "rate", "mag", "split"]].rename(
        columns={"mag": "inj_mag", "split": "inj_split"})  # fin already has a measured `mag`
    fin = fin.merge(objs, on="syn_id")
    fin["recovered"] = fin["recovered"].astype(float)

    def table(group):
        rows = []
        for key, g in fin.groupby(group):
            mean, lo, hi = tm.bootstrap_ci(g["recovered"].to_numpy(), n_boot=1000)
            rows.append({**dict(zip(group, key if isinstance(key, tuple) else (key,), strict=True)),
                         "findable_object_nights": len(g), "recall": round(mean, 3),
                         "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
        return pd.DataFrame(rows)

    by_cell = table(["rate", "inj_mag"])
    by_split = table(["inj_split"])
    by_rate = table(["rate"])
    print("\nrecall by (rate deg/day, magnitude) - object-nights with >=2 candidate alerts in different exposures")
    print(by_cell.to_string(index=False))
    print("\nby rate:\n", by_rate.to_string(index=False))
    print("\nby split:\n", by_split.to_string(index=False))

    run = new_run(args.label, {"per_cell": args.per_cell, "seed": args.seed,
                                   "efficiency": args.efficiency, "nights": nights,
                                   "candidate_params": {**candidates.DEFAULT_PARAMS, **cand_params},
                                   "link_params": {**tracklets.DEFAULT_PARAMS, **link_params}},
                  seed=args.seed, runs_dir="runs")
    by_cell.to_csv(run / "recall_by_cell.csv", index=False)
    by_split.to_csv(run / "recall_by_split.csv", index=False)
    fin.to_parquet(run / "findable_synthetic.parquet", index=False)
    print(f"\nsaved {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
