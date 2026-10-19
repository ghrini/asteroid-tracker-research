#!/usr/bin/env python3
"""
Write data/manifest.json for the replay window and print a summary table.

The manifest records, per night: split, tarball size, Parquet SHA-256 and size, alert/object
counts, time span, and truth-class counts. Re-run after any change to the data; a changed hash
means the replay data changed and earlier results are not comparable.

Usage:
    python scripts/build_manifest.py
"""
import sys

import pandas as pd

from asteroid_tracker_agent.data import window


def main():
    manifest = window.write_manifest("data/manifest.json")
    rows = []
    for night, rec in manifest["nights"].items():
        rows.append({
            "night": night, "split": rec["split"], "alerts": rec["alerts"],
            "exposures": rec["exposures_pid"], "hours": round((rec["jd_max"] - rec["jd_min"]) * 24, 1),
            "known": rec["known_alerts"], "known_obj": rec["known_objects"],
            "stationary": rec["stationary_alerts"],
        })
    table = pd.DataFrame(rows)
    table["unlabelled"] = table["alerts"] - table["known"] - table["stationary"]
    print(table.to_string(index=False))
    print(f"\ntotal alerts: {table['alerts'].sum():,}  known: {table['known'].sum():,}  "
          f"stationary: {table['stationary'].sum():,}  unlabelled: {table['unlabelled'].sum():,}")
    print("manifest written to data/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
