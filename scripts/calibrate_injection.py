#!/usr/bin/env python3
"""
Calibrate the injection efficiency factor against real known asteroids.

For several efficiencies, generate slow-mover (0.2 deg/day) synthetic objects and compare, for
objects detected at least once, three statistics with those of real known asteroids in the same
two-night blocks and magnitude bins: mean detections per object, share seen on both nights, and
share with an exposure pair within a night. The chosen default (0.70) balances the three.

Usage:
    python scripts/calibrate_injection.py
"""
import sys

import pandas as pd

from asteroid_tracker_agent.data import injection as inj
from asteroid_tracker_agent.data import window

BINS = [(17.5, 18.5, 18.0), (18.5, 19.5, 19.0), (19.5, 20.2, 20.0), (20.2, 21.0, 20.5)]


def real_object_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    known = df[df["truth_known"]]
    for block in inj.BLOCKS:
        g = known[known["night"].isin(block)].groupby("truth_name")
        rows.append(pd.DataFrame({
            "mag": g["magpsf"].median(), "n_det": g.size(), "n_nights": g["night"].nunique(),
            "pair": g.apply(lambda x: (x.groupby("night")["pid"].nunique() >= 2).any(),
                            include_groups=False)}))
    return pd.concat(rows)


def main():
    df = window.load_window()
    real = real_object_stats(df)
    ref = {}
    for lo, hi, m in BINS:
        r = real[(real["mag"] >= lo) & (real["mag"] < hi)]
        ref[m] = (r["n_det"].mean(), (r["n_nights"] >= 2).mean(), r["pair"].mean())
    print("synthetic minus real, for objects detected at least once; columns are the 4 magnitude bins "
          f"{[b[2] for b in BINS]}")
    print("eff   | mean detections                | seen on 2 nights               | pair within a night")
    for eff in (0.55, 0.65, 0.70, 0.75, 0.85, 1.0):
        _, syn = inj.generate_injection(df, seed=7, per_cell=100, efficiency=eff, rates=(0.2,),
                                        mags=tuple(b[2] for b in BINS))
        d = syn[syn["n_detections"] > 0]
        cols = []
        for k_ in range(3):
            vals = []
            for _, _, m in BINS:
                s = d[d["mag"] == m]
                stat = (s["n_detections"].mean(), (s["n_nights_detected"] >= 2).mean(),
                        s["tracklet_possible"].mean())[k_]
                vals.append(stat - ref[m][k_])
            cols.append(" ".join(f"{v:+.2f}" for v in vals))
        print(f"{eff:4.2f}  | {cols[0]:<30} | {cols[1]:<30} | {cols[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
