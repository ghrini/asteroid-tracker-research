#!/usr/bin/env python3
"""
Does an LLM add anything to a trained model? Two offline checks on cases both already judged.

1. Combination: AUC on real tracklets of the trained model alone, the LLM alone, and their average
   (in log-odds), with a paired bootstrap interval for the gain.
2. Cascade: the trained model decides alone when it is confident; only tracklets whose score falls in
   an uncertain band go to the LLM. Reports the share sent to the LLM (the cost saving) and the
   resulting quality. Synthetic movers are scored the same way.

Uses saved LLM results only; makes no API calls.

Usage:
    python scripts/analyze_triage_cascade.py --sample data/triage/test_sample.parquet \
        --results runs/<zero-shot>/results.jsonl runs/<few-shot>/results.jsonl --names zero-shot few-shot
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from summarize_triage import load_results

from asteroid_tracker_agent.triage import baselines, metrics

N_BOOT = 500
BANDS = ((0.02, 0.98), (0.05, 0.95), (0.10, 0.90), (0.20, 0.80), (0.35, 0.65))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(description="Combination and cascade analysis")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--train", default="data/triage/train_aug.parquet")
    args = ap.parse_args()

    loaded = [load_results(p) for p in args.results]
    sample = pd.read_parquet(args.sample)
    keys = set(sample["key"]).intersection(*[set(r["key"]) for r in loaded])
    sample = sample[sample["key"].isin(keys)].reset_index(drop=True)
    tr = pd.read_parquet(args.train)
    gb = baselines.GradBoost().fit(tr, tr["y"].to_numpy().astype(int))
    s_gb = gb.score(sample)
    is_real = sample["sample"].isin(["real_pure", "real_wrong"]).to_numpy()
    syn = (sample["sample"] == "synthetic_pure").to_numpy()
    y = sample["y"].to_numpy()[is_real].astype(int)
    rate = sample["inj_rate"].to_numpy()
    print(f"{len(sample)} cases: {int(is_real.sum())} real ({int((y == 1).sum())} pure / {int((y == 0).sum())} false links), {int(syn.sum())} synthetic movers\n")
    boot = np.random.default_rng(0).integers(0, len(y), (N_BOOT, len(y)))

    for i, res in enumerate(loaded):
        name = args.names[i] if args.names else Path(args.results[i]).parent.name
        p = sample[["key"]].merge(res, on="key", how="left")["p_real"].fillna(0.5).to_numpy()
        print(f"=== {name} ===")
        comb = logit(s_gb) + logit(p)
        auc = {k: metrics.auc(v[is_real], y) for k, v in (("trained model alone", s_gb), ("LLM alone", p), ("average of both", comb))}
        gain = [metrics.auc(comb[is_real][b], y[b]) - metrics.auc(s_gb[is_real][b], y[b]) for b in boot]
        for k, v in auc.items():
            print(f"  AUC {k:22s} {v:.4f}")
        lo, hi = np.percentile(gain, [2.5, 97.5])
        print(f"  gain of the average over the trained model alone: {auc['average of both'] - auc['trained model alone']:+.4f} (95% interval {lo:+.4f} to {hi:+.4f})\n")
        print("  cascade: trained model decides alone when confident; LLM (p_real >= 0.5) decides inside the band")
        print(f"  {'band':>12s} {'sent to LLM':>12s} {'real kept':>10s} {'false accepted':>15s} {'movers 1/day':>13s} {'movers 3/day':>13s}")
        base = s_gb >= 0.5
        for lo_b, hi_b in ((None, None),) + BANDS:
            if lo_b is None:
                dec, routed, label = base, np.zeros(len(sample), bool), "model alone"
            else:
                routed = (s_gb > lo_b) & (s_gb < hi_b)
                dec = np.where(routed, p >= 0.5, base)
                label = f"{lo_b:.2f}-{hi_b:.2f}"
            c = metrics.confusion(dec[is_real].astype(int), y)
            m1, m3 = (dec[syn & (rate == r)].mean() for r in (1.0, 3.0))
            print(f"  {label:>12s} {100 * routed.mean():11.1f}% {c['tpr']:10.3f} {c['fpr']:15.3f} {m1:13.2f} {m3:13.2f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
