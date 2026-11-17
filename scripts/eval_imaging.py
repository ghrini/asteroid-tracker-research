#!/usr/bin/env python3
"""
How well does the picture-to-measurement chain work on synthetic pictures? (no network, no API key)

Runs many random fields, each a sequence of pictures with movers of different speeds and brightness
(random directions), and the same number of fields with no movers. Reports, per kind of mover, how often
it was found, position errors at mid-exposure against the truth, and speed errors; and how many false
movers appeared in the fields with none.

Usage:
    python scripts/eval_imaging.py --fields 20
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

from asteroid_tracker_agent.imaging import pipeline, synth
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, offset_to_sky

JD0 = 2461330.6
KINDS = {   # name: (speed arcsec/s, magnitude)
    "fast 7 deg/day, mag 17.5": (0.30, 17.5),
    "main belt 0.25 deg/day, mag 18.5": (0.0104, 18.5),
    "medium 1.2 deg/day, mag 19.6 (faint)": (0.05, 19.6),
}


def main():
    ap = argparse.ArgumentParser(description="Evaluate the imaging chain on synthetic fields")
    ap.add_argument("--fields", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(42)
    rows, false_tracks, t0 = [], [], time.time()
    for k in range(args.fields):
        ra0, dec0 = float(rng.uniform(0, 360)), float(rng.uniform(-30, 60))
        movers = []
        for name, (speed, mag) in KINDS.items():
            pa = rng.uniform(0, 2 * np.pi)
            # start inside the central part of the field so the whole track stays in the pictures
            off = rng.uniform(-250, 250, 2)
            mra, mdec = offset_to_sky(ra0, dec0, off[0], off[1])
            movers.append(synth.Mover(name, float(mra), float(mdec), JD0, speed * np.sin(pa), speed * np.cos(pa), mag))
        cfg = synth.SynthConfig(seed=1000 + k)
        seq = synth.make_sequence(ra0, dec0, JD0, movers=tuple(movers), cfg=cfg)
        res = pipeline.process_sequence(seq.frames, seq.catalog)
        claimed = set()
        for m in movers:
            truth = seq.truth[seq.truth.name == m.name]
            best = None
            for tid, g in res.tracklets.groupby("track_id") if len(res.tracklets) else []:
                j = g.merge(truth, on="frame", suffixes=("", "_t"))
                if len(j) == 0:
                    continue
                err = angular_sep_arcsec(j.ra, j.dec, j.ra_t, j.dec_t)
                if err.max() < 2.0 and (best is None or err.mean() < best[1].mean()):
                    best = (tid, err, g)
            if best:
                tid, err, g = best
                claimed.add(tid)
                rows.append({"kind": m.name, "found": True, "n_det": len(g), "max_err": float(err.max()),
                             "mean_err": float(err.mean()),
                             "speed_err_pct": 100 * abs(g.rate_arcsec_s.iloc[0] / np.hypot(m.rate_east, m.rate_north) - 1)})
            else:
                rows.append({"kind": m.name, "found": False})
        extra = (set(res.tracklets.track_id) if len(res.tracklets) else set()) - claimed
        false_tracks.append(len(extra))
        empty = synth.make_sequence(ra0, dec0, JD0, cfg=synth.SynthConfig(seed=5000 + k, cosmic_rays_per_frame=8))
        false_tracks.append(pipeline.process_sequence(empty.frames, empty.catalog).tracklets.pipe(
            lambda t: t.track_id.nunique() if len(t) else 0))
    df = pd.DataFrame(rows)
    print(f"{args.fields} fields with 3 movers each, {args.fields} empty fields; {time.time() - t0:.0f} s\n")
    for kind, g in df.groupby("kind", sort=False):
        f = g[g.found]
        print(f"{kind:40s} found {len(f)}/{len(g)}"
              + (f" | detections per track {f.n_det.mean():.1f} of 5 | position error mean {f.mean_err.mean():.2f}\""
                 f" (worst {f.max_err.max():.2f}\") | speed error {f.speed_err_pct.median():.1f}% median" if len(f) else ""))
    print(f"\nfalse movers: {sum(false_tracks)} in {len(false_tracks)} sequences (fields with and without movers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
