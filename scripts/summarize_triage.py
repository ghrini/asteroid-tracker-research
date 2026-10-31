#!/usr/bin/env python3
"""
Stage 3 of the triage experiment (E3): score the LLM and the non-LLM baselines on one sample.

All methods are judged on the SAME tracklets. Baselines are trained on the tune tables only
(real-only and real+injected). The LLM's "uncertain" answers are reported under both policies
(treated as reject = conservative, treated as accept = permissive); with prompt v2 a third policy
thresholds the stated probability at 0.5.

Columns
  auc               ranking quality on real tracklets (pure vs false link), 95% bootstrap interval
  real_kept         share of real single-object tracklets accepted (higher is better)
  false_accepted    share of false links accepted (lower is better)
  prec@4.2%         share of accepted tracklets that are real if 4.2% of all tracklets are false links
  kept@5%fpr        share of real tracklets kept when the method's score threshold lets 5% of false links through
  syn_<rate>        share of injected synthetic movers accepted at that speed (deg/day), 95% Wilson interval

Usage:
    python scripts/summarize_triage.py --sample data/triage/test_sample.parquet --results runs/<run>/results.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from asteroid_tracker_agent.triage import baselines, metrics, vetting

N_BOOT = 500
NATURAL_WRONG_SHARE = 0.042       # share of false links among judged tune-night tracklets


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def fmt(v: float, lo: float | None = None, hi: float | None = None, nd: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    s = f"{v:.{nd}f}"
    return s if lo is None else f"{s} ({lo:.{nd}f}-{hi:.{nd}f})"


def load_results(path: str) -> pd.DataFrame:
    """Saved results with one row per case: quota/budget rows dropped, a valid answer preferred over a
    failed one, otherwise the latest."""
    df = pd.DataFrame([json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()])
    df = df[~df["error_kind"].isin(vetting.NOT_RESULTS)]
    return df.sort_values("ok", kind="stable").drop_duplicates("key", keep="last").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description="Summarise a triage experiment")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--results", nargs="*", default=[], help="one or more results.jsonl (LLM conditions)")
    ap.add_argument("--names", nargs="*", default=None, help="display names for the results files")
    ap.add_argument("--train-dir", default="data/triage")
    ap.add_argument("--out", default=None, help="write the table to this CSV")
    args = ap.parse_args()

    sample = pd.read_parquet(args.sample)
    loaded = [load_results(p) for p in args.results]
    if loaded:   # a matched comparison: only cases that every LLM condition has answered
        total = len(sample)
        covered = set(sample["key"]).intersection(*[set(r["key"]) for r in loaded])
        sample = sample[sample["key"].isin(covered)].reset_index(drop=True)
        print(f"scoring the {len(sample)} of {total} sample cases that every LLM condition has answered\n")
    real = sample[sample["sample"].isin(["real_pure", "real_wrong"])]
    syn = sample[sample["sample"] == "synthetic_pure"]
    y = real["y"].to_numpy().astype(int)
    pair = (real["n_det"] == 2).to_numpy()
    rates = sorted(syn["inj_rate"].dropna().unique())
    print(f"sample: {len(real)} real ({int((y == 1).sum())} pure / {int((y == 0).sum())} wrong; "
          f"{int(pair.sum())} two-point tracklets), {len(syn)} synthetic pure at speeds {[float(r) for r in rates]}\n")

    boot = np.random.default_rng(0).integers(0, len(y), (N_BOOT, len(y)))
    rows = []

    def add(name, d_real, s_real, d_syn):
        d_real = np.asarray(d_real).astype(int)
        s_real = np.asarray(s_real, float)

        def stats(idx):
            yy, dd, ss = y[idx], d_real[idx], s_real[idx]
            c = metrics.confusion(dd, yy)
            return (metrics.auc(ss, yy), c["tpr"], c["fpr"],
                    metrics.precision_at_prevalence(c["tpr"], c["fpr"], NATURAL_WRONG_SHARE),
                    metrics.tpr_at_fpr(ss, yy, 0.05))

        point = stats(np.arange(len(y)))
        draws = np.array([stats(b) for b in boot])
        lo, hi = np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)
        row = {"method": name, "auc": fmt(point[0], lo[0], hi[0]), "real_kept": fmt(point[1], lo[1], hi[1]),
               "false_accepted": fmt(point[2], lo[2], hi[2]), "prec@4.2%": fmt(point[3], lo[3], hi[3]),
               "kept@5%fpr": fmt(point[4], lo[4], hi[4])}
        pm, pn = pair & (y == 1), pair & (y == 0)
        row["auc_pairs"] = fmt(metrics.auc(s_real[pair], y[pair])) if pm.any() and pn.any() else "n/a"
        for r in rates:
            m = (syn["inj_rate"] == r).to_numpy()
            k, n = int(np.asarray(d_syn)[m].sum()), int(m.sum())
            row[f"syn_{r:g}"] = fmt(k / n if n else float("nan"), *wilson(k, n), nd=2)
        rows.append(row)

    train_dir = Path(args.train_dir)
    for label, f in (("real-only", "train_real.parquet"), ("real+injected", "train_aug.parquet")):
        tr = pd.read_parquet(train_dir / f)
        ytr = tr["y"].to_numpy().astype(int)
        for B in (baselines.LogReg, baselines.GradBoost):
            b = B().fit(tr, ytr)
            add(f"{b.name} ({label})", (b.score(real) >= 0.5).astype(int), b.score(real),
                (b.score(syn) >= 0.5).astype(int))
    add("accept all (no triage)", np.ones(len(real), int), np.ones(len(real)), np.ones(len(syn), int))
    rr = baselines.RateRule(1.0)
    add("rate rule <= 1 deg/day", rr.decide(real), rr.score(real), rr.decide(syn))

    reliability = []
    is_real = sample["sample"].isin(["real_pure", "real_wrong"]).to_numpy()
    is_syn = (sample["sample"] == "synthetic_pure").to_numpy()
    for i, path in enumerate(args.results):
        name = args.names[i] if args.names and i < len(args.names) else Path(path).parent.name
        res = loaded[i][loaded[i]["key"].isin(sample["key"])]
        m = sample[["key"]].merge(res, on="key", how="left")
        covered = m["decision"].notna().to_numpy()
        print(f"{name}: {int(covered.sum())}/{len(m)} cases have results")
        score = np.where(m["decision"] == "reject", 0.5 - 0.5 * m["confidence"].fillna(0).to_numpy(),
                         np.where(m["decision"] == "accept", 0.5 + 0.5 * m["confidence"].fillna(0).to_numpy(), 0.5))
        has_p = "p_real" in m and m["p_real"].notna().any()
        if has_p:
            score = m["p_real"].fillna(0.5).to_numpy()
        dec = m["decision"].fillna("uncertain").to_numpy()
        for pol, accept_set in (("uncertain=reject", {"accept"}), ("uncertain=accept", {"accept", "uncertain"})):
            d = np.array([x in accept_set for x in dec]).astype(int)
            add(f"LLM {name} [{pol}]", d[is_real], score[is_real], d[is_syn])
        if has_p:
            d = (score >= 0.5).astype(int)
            add(f"LLM {name} [p_real>=0.5]", d[is_real], score[is_real], d[is_syn])
        reliability.append({
            "condition": name, "cases": len(m), "with_result": int(covered.sum()),
            "valid_rate": float(res["ok"].mean()) if len(res) else np.nan,
            "uncertain_share": float((res["decision"] == "uncertain").mean()) if len(res) else np.nan,
            "median_latency_s": float(res["latency_s"].median()), "p90_latency_s": float(res["latency_s"].quantile(0.9)),
            "median_api_latency_s": float(res["api_latency_s"].median()) if "api_latency_s" in res else None,
            "tokens_per_case": float((res["prompt_tokens"] + res["output_tokens"] + res["thinking_tokens"]).mean()),
            "retried_share": float((res["attempts"] > 1).mean()),
            "error_kinds": res.loc[~res["ok"], "error_kind"].value_counts().to_dict()})

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(table.to_string(index=False))
    if reliability:
        print("\nreliability:")
        for r in reliability:
            print(" ", json.dumps(r))
    if args.out:
        table.to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
