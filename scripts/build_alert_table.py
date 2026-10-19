#!/usr/bin/env python3
"""
Download one night of the public ZTF alert archive and convert it to a Parquet table.

Usage:
    python scripts/build_alert_table.py --night 20261017
    python scripts/build_alert_table.py --night 20260929 20260930 20261001   # several nights
    python scripts/build_alert_table.py --night 20261017 --limit 5000     # quick trial
    python scripts/build_alert_table.py --list                            # newest nights and sizes

Nightly tarballs are 2-11 GB (mostly image stamps). The Parquet table keeps only the tabular
candidate fields (see data/alerts.py) and is a few percent of that size.
"""
import argparse
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

from asteroid_tracker_agent import config
from asteroid_tracker_agent.data import alerts


def main():
    parser = argparse.ArgumentParser(description="Build a Parquet table from one ZTF alert night")
    parser.add_argument("--night", nargs="+", help="UTC night(s), YYYYMMDD; finished nights are skipped")
    parser.add_argument("--limit", type=int, default=None, help="Stop after N alerts (trial runs)")
    parser.add_argument("--list", action="store_true", help="List the newest nights and exit")
    parser.add_argument("--dir", default=str(config.DATA_DIR / "alerts"), help="Data directory")
    args = parser.parse_args()

    if args.list:
        for row in alerts.list_nights()[-20:]:
            print(f"{row['night']}  {row['modified']:<17}  {row['size_text']}")
        return 0
    if not args.night:
        parser.error("--night is required (or use --list)")

    out_dir = Path(args.dir)
    for night in args.night:
        suffix = f"_first{args.limit}" if args.limit else ""
        out_path = out_dir / f"ztf_alerts_{night}{suffix}.parquet"
        if out_path.exists() and pq.read_metadata(out_path).num_rows > 0 and not args.limit:
            print(f"{night}: already done ({pq.read_metadata(out_path).num_rows:,} alerts), skipping")
            continue
        t0 = time.time()
        tar_path = alerts.download_night(night, out_dir)
        print(f"{night}: tarball {tar_path.stat().st_size / 1e9:.2f} GB [{time.time() - t0:.0f} s]", flush=True)
        if tar_path.stat().st_size < 1000:  # the archive publishes 74-byte files for nights with no data
            print(f"{night}: empty night, skipping")
            continue
        t1 = time.time()
        tmp_path = out_path.with_suffix(".parquet.part")  # never leave a half-written table
        n = alerts.alerts_to_parquet(tar_path, tmp_path, limit=args.limit)
        tmp_path.replace(out_path)
        print(f"{night}: wrote {n:,} alerts -> {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) "
              f"[{time.time() - t1:.0f} s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
