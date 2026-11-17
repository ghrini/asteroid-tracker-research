#!/usr/bin/env python3
"""
How many labelled examples does a trained model need before it beats the LLM?

The trained baselines normally learn from about 98,000 labelled tune-night tracklets. A new survey
would start with far fewer. This trains the same models on small random, class-balanced subsets of
the tune tracklets (injected movers included, as in the "real + injected" baseline) and scores them on
the same test cases the LLM judged. Reports ranking quality (AUC on real tracklets) and how many
injected movers at 1 and 3 deg/day are accepted, as mean +- spread over repeated draws.

Uses saved LLM results only; makes no API calls.

Usage:
    python scripts/analyze_label_efficiency.py --sample data/triage/test_sample.parquet \
        --results runs/<zero-shot>/results.jsonl runs/<few-shot>/results.jsonl --names zero-shot few-shot
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from summarize_triage import load_results

from asteroid_tracker_agent.triage import baselines, metrics

SIZES = (10, 20, 50, 100, 200, 500, 2000, 10000)
DRAWS = 10


def main():
    ap = argparse.ArgumentParser(description="Label-efficiency comparison")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--train", default="data/triage/train_aug.parquet")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    loaded = [load_results(p) for p in args.results]
    sample = pd.read_parquet(args.sample)
    keys = set(sample["key"]).intersection(*[set(r["key"]) for r in loaded])
    sample = sample[sample["key"].isin(keys)].reset_index(drop=True)
    is_real = sample["sample"].isin(["real_pure", "real_wrong"]).to_numpy()
    syn = (sample["sample"] == "synthetic_pure").to_numpy()
    y = sample["y"].to_numpy()[is_real].astype(int)
    rate = sample["inj_rate"].to_numpy()
    tr = pd.read_parquet(args.train)
    pos, neg = tr[tr["y"] == 1], tr[tr["y"] == 0]
    print(f"test cases: {len(sample)} ({int(is_real.sum())} real, {int(syn.sum())} injected movers); "
          f"training pool: {len(pos):,} pure, {len(neg):,} false links\n")

    print("LLM (no training labels; few-shot sees 8):")
    for i, res in enumerate(loaded):
        name = args.names[i] if args.names else f"llm{i}"
        m = sample[["key"]].merge(res, on="key", how="left")
        p = m["p_real"].fillna(0.5).to_numpy()
        d = p >= 0.5
        print(f"  {name:10s} AUC {metrics.auc(p[is_real], y):.3f}   movers accepted 1/day {d[syn & (rate == 1.0)].mean():.2f}, "
              f"3/day {d[syn & (rate == 3.0)].mean():.2f}")

    print(f"\ntrained models on n labelled tracklets (half pure, half false links; mean +- sd over {DRAWS} draws):")
    print(f"  {'n':>6s} | {'logreg AUC':>14s} {'movers 1/3':>11s} | {'gradboost AUC':>14s} {'movers 1/3':>11s}")
    rng = np.random.default_rng(0)
    for n in SIZES:
        out = {}
        for B in (baselines.LogReg, baselines.GradBoost):
            aucs, m1, m3 = [], [], []
            for _ in range(DRAWS):
                half = n // 2
                sub = pd.concat([pos.sample(half, random_state=int(rng.integers(1 << 30))),
                                 neg.sample(min(half, len(neg)), random_state=int(rng.integers(1 << 30)))])
                b = B().fit(sub, sub["y"].to_numpy().astype(int))
                s = b.score(sample)
                aucs.append(metrics.auc(s[is_real], y))
                dec = s >= 0.5
                m1.append(dec[syn & (rate == 1.0)].mean())
                m3.append(dec[syn & (rate == 3.0)].mean())
            out[B.__name__] = (np.mean(aucs), np.std(aucs), np.mean(m1), np.mean(m3))
        lr, gb = out["LogReg"], out["GradBoost"]
        print(f"  {n:6d} | {lr[0]:.3f} +- {lr[1]:.3f} {lr[2]:5.2f}/{lr[3]:4.2f} | {gb[0]:.3f} +- {gb[1]:.3f} {gb[2]:5.2f}/{gb[3]:4.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
