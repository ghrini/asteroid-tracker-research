#!/usr/bin/env python3
"""
See the picture-to-measurement chain work on synthetic pictures (no network, no API key).

Makes 5 synthetic pictures of a star field with three asteroids (fast, slow, faint), runs the chain
(find dots, tie pixels to the sky, find movers), prints the measurements next to the true positions,
writes measurements.csv and a TEST ADES file, and draws docs/figures/imaging_demo.png.

Usage:
    python scripts/demo_imaging.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from asteroid_tracker_agent.imaging import pipeline, synth
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec

JD0 = 2461330.6
MOVERS = (
    synth.Mover("fast (7 deg/day)", 150.02, 20.01, JD0, 0.30, -0.10, 17.5),
    synth.Mover("slow (0.3 deg/day)", 149.98, 19.99, JD0, 0.012, 0.004, 18.5),
    synth.Mover("faint (mag 19.6)", 150.03, 19.97, JD0, -0.05, 0.02, 19.6),
)


def stretch(img):
    lo, hi = np.percentile(img, [5, 99.7])
    return np.arcsinh(np.clip((img - lo) / max(hi - lo, 1e-9), 0, None) * 10) / np.arcsinh(10)


def main():
    ap = argparse.ArgumentParser(description="Synthetic picture-to-measurement demo")
    ap.add_argument("--out-dir", default="runs/imaging_demo")
    ap.add_argument("--figure", default="docs/figures/imaging_demo.png")
    args = ap.parse_args()

    seq = synth.make_sequence(150.0, 20.0, JD0, movers=MOVERS)
    res = pipeline.process_sequence(seq.frames, seq.catalog)
    info = pipeline.write_outputs(res, args.out_dir)
    print(f"{len(seq.frames)} synthetic pictures, {len(seq.catalog)} catalogue stars; problems: {res.problems or 'none'}")
    for k, s in enumerate(res.solutions):
        print(f"  picture {k}: {s.n_stars} stars matched, fit residual {s.rms_arcsec:.2f} arcsec")
    print(f"\nmoving objects found: {info['tracklets']}  (written to {args.out_dir}/measurements.csv and report.psv)")
    names = {}
    for tid, g in res.tracklets.groupby("track_id"):
        best = min(MOVERS, key=lambda m: angular_sep_arcsec(
            *seq.truth[(seq.truth.name == m.name) & (seq.truth.frame == g.frame.iloc[0])][["ra", "dec"]].iloc[0],
            g.ra.iloc[0], g.dec.iloc[0]))
        names[tid] = best.name
        j = g.merge(seq.truth[seq.truth.name == best.name], on="frame", suffixes=("", "_t"))
        err = angular_sep_arcsec(j.ra, j.dec, j.ra_t, j.dec_t)
        print(f"  {best.name:20s} {len(g)} pictures | speed {g.rate_arcsec_s.iloc[0] * 24:.2f} deg/day "
              f"(true {np.hypot(best.rate_east, best.rate_north) * 24:.2f}) | brightness {g.mag.mean():.2f} "
              f"(true {best.mag}) | position error vs truth: {', '.join(f'{e:.2f}' for e in err)} arcsec")

    # ---- figure: one full picture with the found movers, and cut-outs of each mover in every picture
    n = len(seq.frames)
    fig = plt.figure(figsize=(15, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(len(MOVERS), n + 3)
    ax = fig.add_subplot(gs[:, :3])
    ax.imshow(stretch(seq.frames[0].data), cmap="gray", origin="lower")
    colours = ["#ff7f0e", "#2ca02c", "#d62728"]
    for c, (tid, g) in zip(colours, res.tracklets.groupby("track_id"), strict=False):
        ax.plot(g.x, g.y, "-", color=c, lw=1.2)
        ax.add_patch(plt.Circle((g.x.iloc[0], g.y.iloc[0]), 14, fill=False, color=c, lw=1.5))
        ax.text(g.x.iloc[0] + 16, g.y.iloc[0] + 10, names[tid], color=c, fontsize=10, weight="bold")
    ax.set_title("Synthetic picture 1 of 5: circles = moving objects found,\nlines = their paths over the 5 pictures",
                 fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    for row, (c, (tid, g)) in enumerate(zip(colours, res.tracklets.groupby("track_id"), strict=False)):
        cx, cy = g.x.mean(), g.y.mean()
        half = max(20, int(np.ptp(g.x) / 2 + 12), int(np.ptp(g.y) / 2 + 12))
        for k in range(n):
            a = fig.add_subplot(gs[row, 3 + k])
            cut = seq.frames[k].data[int(cy) - half:int(cy) + half, int(cx) - half:int(cx) + half]
            a.imshow(stretch(cut), cmap="gray", origin="lower")
            hit = g[g.frame == k]
            if len(hit):
                a.add_patch(plt.Circle((hit.x.iloc[0] - (int(cx) - half), hit.y.iloc[0] - (int(cy) - half)), 5,
                                       fill=False, color=c, lw=1.3))
            a.set_xticks([])
            a.set_yticks([])
            if row == 0:
                a.set_title(f"picture {k + 1}\n+{k * 2} min", fontsize=9)
            if k == 0:
                a.set_ylabel(names[tid], color=c, fontsize=9, weight="bold")
    fig.suptitle("From pictures to asteroid positions (synthetic pictures; the true answers are known)", fontsize=13)
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=110)
    print(f"\nfigure: {args.figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
