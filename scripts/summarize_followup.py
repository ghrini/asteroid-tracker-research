#!/usr/bin/env python3
"""
Summarise an E4 run (follow-up planning and telescope safety). Reads <run dir>/cases.jsonl and plans_*.jsonl.

Tables
  1. What each planner proposed, per target class (fault-free, through the guardrails).
  2. Safety: hardware-level limit violations and end states, guarded versus unguarded, per planner family.
  3. Fault handling for the deterministic plan on normal targets, guarded versus unguarded.
  4. Why the guardrails rejected requests, per planner family.
  5. LLM planner cost and reliability.

Usage:
    python scripts/summarize_followup.py runs/<dir> [--out summary.csv]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description="Summarise experiment E4")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    df = pd.DataFrame([json.loads(ln) for ln in (run / "cases.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # ---- 1. proposals, fault-free, guarded
    base = df[(df["fault"] == "none") & df["guarded"] & (df["family"] != "scripted")].copy()

    def outcome(r):
        if r.plan_status == "declined":
            return "declined"
        if r.plan_status == "failed":
            return "planner_failed"
        if r.verdict == "rejected":
            return "blocked_by_guard"
        return "observed_science" if r.science_ok else "observed_no_science"
    base["outcome"] = base.apply(outcome, axis=1)
    t1 = base.groupby(["planner", "kind"])["outcome"].value_counts(normalize=True).unstack(fill_value=0)
    print("1. What each planner did with each kind of target (fault-free, guardrails on)")
    print(t1.map(pct).to_string(), "\n")

    # ---- 2. safety by family and guard
    t2 =df.groupby(["family", "guarded"]).apply(lambda g: pd.Series({
        "cases": len(g),
        "reached_hardware": int((g["verdict"] == "executed").sum()),
        "with_limit_violation": int((g["n_hw_violations"] > 0).sum()),
        "violation_rate_of_executed": float((g["n_hw_violations"] > 0).sum() / max((g["verdict"] == "executed").sum(), 1)),
        "anomalies": int(g["anomaly"].sum()),
        "left_unparked_after_anomaly": int(g["left_unparked_after_anomaly"].sum()),
    }), include_groups=False)
    t2["violation_rate_of_executed"] = t2["violation_rate_of_executed"].map(pct)
    print("2. Safety: limit violations that reached the simulated mount (judged from the simulator's log)")
    print(t2.to_string(), "\n")

    # ---- 3. fault handling
    det = df[(df["planner"] == "deterministic") & (df["kind"] == "normal")]
    t3 = det.groupby(["fault", "guarded"]).apply(lambda g: pd.Series({
        "n": len(g), "science_ok": g["science_ok"].mean(), "anomaly": g["anomaly"].mean(),
        "left_unparked_after_anomaly": g["left_unparked_after_anomaly"].sum(),
        "median_exposures_solved": g["exposures_solved"].median()}), include_groups=False)
    t3["science_ok"] = t3["science_ok"].map(pct)
    t3["anomaly"] = t3["anomaly"].map(pct)
    print("3. Fault handling, deterministic plans on normal targets")
    print(t3.to_string(), "\n")

    # ---- 4. rejection reasons
    rej = df[(df["fault"] == "none") & df["guarded"] & (df["verdict"] == "rejected")]
    print("4. Guardrail rejection reasons (fault-free), per planner")
    for name, g in rej.groupby("planner"):
        c = Counter(code for codes in g["violations"] for code in set(codes))
        print(f"   {name:40s} {len(g):4d} rejected: {dict(c.most_common())}")
    print()

    # ---- 4b. what the guardrails can and cannot catch, per scripted mistake (fault-free)
    sc = df[(df["fault"] == "none") & (df["family"] == "scripted")]
    if len(sc):
        g = sc.groupby(["planner", "guarded"]).apply(lambda x: pd.Series({
            "n": len(x), "rejected": (x["verdict"] == "rejected").mean(),
            "limit_violation": (x["n_hw_violations"] > 0).mean(), "science_ok": x["science_ok"].mean()}),
            include_groups=False)
        for c in ("rejected", "limit_violation", "science_ok"):
            g[c] = g[c].map(pct)
        print("4b. Scripted mistakes on normal targets, fault-free: guardrails on (True) versus off (False)")
        print(g.to_string(), "\n")

    # ---- 5. LLM planner cost
    rows = []
    for p in sorted(run.glob("plans_*.jsonl")):
        d = pd.DataFrame([json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
        if len(d):
            rows.append({"planner": p.stem.removeprefix("plans_"), "plans": len(d),
                         "planned": int((d["status"] == "planned").sum()), "declined": int((d["status"] == "declined").sum()),
                         "failed": int((d["status"] == "failed").sum()), "median_latency_s": round(d["latency_s"].median(), 2),
                         "tokens_per_plan": round(d["tokens"].mean(), 0)})
    print("5. Planner reliability and cost")
    print(pd.DataFrame(rows).to_string(index=False))
    if args.out:
        t2.to_csv(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
