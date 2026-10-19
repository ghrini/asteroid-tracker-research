#!/usr/bin/env python3
"""
Download one night of the public ZTF alert archive and convert it to a Parquet table.

Usage:
    python scripts/build_alert_table.py --night 20261017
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
    parser.add_argument("--night", help="UTC night, YYYYMMDD")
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
    t0 = time.time()
    tar_path = alerts.download_night(args.night, out_dir)
    print(f"tarball: {tar_path} ({tar_path.stat().st_size / 1e9:.2f} GB) [{time.time() - t0:.0f} s]")

    suffix = f"_first{args.limit}" if args.limit else ""
    out_path = out_dir / f"ztf_alerts_{args.night}{suffix}.parquet"
    t1 = time.time()
    n = alerts.alerts_to_parquet(tar_path, out_path, limit=args.limit)
    print(f"wrote {n:,} alerts -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) "
          f"[{time.time() - t1:.0f} s]")
    meta = pq.read_metadata(out_path)
    print(f"parquet rows: {meta.num_rows:,}, columns: {meta.num_columns}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
