#!/usr/bin/env python3
"""
Spot-check ZTF's "known object nearby" labels against JPL Horizons.

Takes N random alerts that ZTF says are near a known asteroid, asks Horizons where that asteroid
really was at the alert time (observer code I41), and reports the position residuals. If the
residuals are small the weak label (`ssnamenr`) is usable as an answer key.

Usage:
    python scripts/spot_check_truth.py --night 20261017 --n 50
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from asteroid_tracker_agent import config
from asteroid_tracker_agent.data import truth
from asteroid_tracker_agent.utils.runs import new_run


def main():
    parser = argparse.ArgumentParser(description="Spot-check known-object labels vs Horizons")
    parser.add_argument("--night", required=True, help="UTC night YYYYMMDD (table must exist)")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-ssdistnr", type=float, default=5.0,
                        help="Only alerts ZTF places within this many arcsec of the object")
    parser.add_argument("--include-provisional", action="store_true",
                        help="Also sample provisional designations (not reliably verifiable)")
    parser.add_argument("--dir", default=str(config.DATA_DIR / "alerts"))
    args = parser.parse_args()

    table = Path(args.dir) / f"ztf_alerts_{args.night}.parquet"
    if not table.exists():
        sys.exit(f"{table} not found; run scripts/build_alert_table.py --night {args.night} first")
    df = pd.read_parquet(table)
    sample = truth.select_known_object_alerts(df, args.n, args.seed, args.max_ssdistnr,
                                              numbered_only=not args.include_provisional)
    print(f"{len(df):,} alerts; {len(sample)} sampled (one per object, seed {args.seed})")

    result = truth.spot_check(sample)
    summary = truth.summarize_spot_check(result)

    run = new_run("truth-spot-check", {"night": args.night, "n": args.n,
                                       "max_ssdistnr": args.max_ssdistnr,
                                       "numbered_only": not args.include_provisional},
                  seed=args.seed, runs_dir="runs")
    result.to_csv(run / "spot_check.csv", index=False)
    (run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"details: {run / 'spot_check.csv'}")
    failed = result[result["error"].notna()]
    if len(failed):
        print(f"{len(failed)} lookups failed, e.g. {failed.iloc[0]['ssnamenr']}: {failed.iloc[0]['error']}")
    worst = result.sort_values("sep_arcsec", ascending=False).head(3)
    print("largest residuals:")
    print(worst[["ssnamenr", "sep_arcsec", "ssdistnr_ztf", "magpsf", "v_jpl"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
