#!/usr/bin/env python3
"""
Stage 1 of the triage experiment (E3): build reproducible samples and baseline training tables.

Writes under data/triage/:
  <split>_sample.parquet   stratified sample of judged tracklets: features, label y, case-file JSON
  train_real.parquet       all judged TUNE tracklets (real only)             -> baseline training
  train_aug.parquet        all judged TUNE tracklets + injected synthetic    -> baseline training (augmented)

Samples contain real pure and real wrong tracklets (class-balanced) plus pure synthetic movers at
three injected speeds. Test synthetic objects (seed 11) differ from training ones (seed 5).
Prompt development uses ONLY the tune sample; the test sample is touched once the prompt is frozen.

Usage:
    python scripts/build_triage_sample.py --split tune --n-per-class 40 --n-per-rate 20
    python scripts/build_triage_sample.py --split test  --n-per-class 300 --n-per-rate 100
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from asteroid_tracker_agent.data import injection, window
from asteroid_tracker_agent.triage import case_files, dataset
from asteroid_tracker_agent.triage.features import FEATURE_COLUMNS
from asteroid_tracker_agent.utils.runs import new_run

TRAIN_SEED, TEST_SEED = 5, 11
RATES = (0.2, 1.0, 3.0)


def main():
    ap = argparse.ArgumentParser(description="Build triage samples and training tables")
    ap.add_argument("--split", choices=["tune", "test"], required=True)
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--n-per-rate", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--preset", default="wide")
    ap.add_argument("--out-dir", default="data/triage")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    real = window.load_window()
    syn_seed = TRAIN_SEED if args.split == "tune" else TEST_SEED
    syn_alerts, syn_obj = injection.generate_injection(real, seed=syn_seed, per_cell=100, efficiency=0.70)
    rate_of = dict(zip(syn_obj["syn_id"].astype(float), syn_obj["rate"], strict=True))
    print(f"{args.split}: {len(syn_obj)} synthetic objects (seed {syn_seed}), {len(syn_alerts):,} alerts", flush=True)

    nds = dataset.build_split(args.split, args.preset, synthetic=syn_alerts)
    print("tracklets:", sum(len(n.table) for n in nds), flush=True)

    sample = case_files.sample_cases(
        nds, args.n_per_class, seed=args.seed,
        extra_pure_by_rate={"by_rate": dict.fromkeys(RATES, args.n_per_rate), "rate_of": rate_of})
    by_night = {nd.night: nd for nd in nds}
    sample["key"] = sample["night"] + ":" + sample["tracklet_id"].astype(int).astype(str)
    sample["case"] = [case_files.case_json(case_files.build_case(by_night[r.night], int(r.tracklet_id)))
                      for r in sample.itertuples()]
    keep = ["key", "night", "split", "tracklet_id", "sample", "y", "inj_rate", "name", *FEATURE_COLUMNS, "case"]
    sample[keep].to_parquet(out / f"{args.split}_sample.parquet", index=False)
    print(sample["sample"].value_counts().to_dict(), flush=True)
    print(f"case JSON: median {sample['case'].str.len().median():.0f} characters")

    if args.split == "tune":
        real_only = pd.concat([n.table for n in dataset.build_split("tune", args.preset)], ignore_index=True)
        aug = pd.concat([n.table for n in nds], ignore_index=True)
        for name, t in (("train_real", real_only), ("train_aug", aug)):
            j = dataset.judged(t)
            j[["night", "tracklet_id", "y", *FEATURE_COLUMNS]].to_parquet(out / f"{name}.parquet", index=False)
            print(f"{name}: {len(j):,} judged tracklets, wrong {100 * (j.y == 0).mean():.1f}%")
    run = new_run(f"triage-sample-{args.split}", {"split": args.split, "n_per_class": args.n_per_class,
                                                   "n_per_rate": args.n_per_rate, "seed": args.seed,
                                                   "synthetic_seed": syn_seed, "preset": args.preset},
                  seed=args.seed, runs_dir="runs")
    (run / "sample_counts.json").write_text(json.dumps(sample["sample"].value_counts().to_dict()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
