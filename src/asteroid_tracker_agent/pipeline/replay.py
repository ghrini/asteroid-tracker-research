"""Replay a night in time order and measure when tracklets become available.

The archive has no alert publication times, so alerts are assumed to arrive `alert_delay_min`
after their exposure time `jd` (default 0: this isolates the pipeline; real ZTF delays are minutes
and add to every number here). Every `update_minutes` of simulated time the pipeline runs on all
candidates received so far.

Two latencies are separated on purpose:
- intrinsic: time between an object's first and second exposure (set by the survey cadence;
  no software can beat it, since a tracklet needs two detections);
- after-second: time from the second detection's arrival to the update at which a PURE tracklet
  of that object first appears (update cadence + compute time + any wait for a linkable detection
  when the first two exposures are too close in time or too short a move to link);
- total: first detection to first pure tracklet.

Pipeline stages see only blinded data; truth is used afterwards to decide which tracklets are pure.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.pipeline import candidates, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels


def replay_night(full: pd.DataFrame, update_minutes: float = 15.0, alert_delay_min: float = 0.0,
                 link_params: dict | None = None, cand_params: dict | None = None):
    """Run the blind pipeline as a stream. Returns (updates, ready).

    updates: one row per update (time, alerts received, candidates, tracklets, compute seconds).
    ready:   one row per known object with the update time its first pure tracklet appeared.
    """
    link_params = link_params or {}
    cand_params = cand_params or {}
    full = full.sort_values("jd").reset_index(drop=True)
    blind = hide_labels(full)
    arrive = full["jd"].to_numpy() + alert_delay_min / 1440.0
    t_start, t_end = float(arrive.min()), float(arrive.max())
    step = update_minutes / 1440.0
    times = np.arange(t_start + step, t_end + step, step)
    if len(times) == 0 or times[-1] < t_end - 1e-9:  # always finish with an update that sees everything
        times = np.append(times, t_end)

    first_ready: dict[str, float] = {}
    rows = []
    for t in times:
        n_recv = int(np.searchsorted(arrive, t + 1e-9, side="right"))
        t0 = time.perf_counter()
        cands = candidates.select_candidates(blind.iloc[:n_recv], **cand_params)
        members = tracklets.link_night(cands, **link_params)
        compute = time.perf_counter() - t0
        n_tracks = members["tracklet_id"].nunique() if len(members) else 0
        if len(members):
            truth = full.iloc[:n_recv]
            tracks = tm.classify_tracklets(members, truth)
            pure_ids = set(tracks.loc[tracks["cls"] == "pure", "tracklet_id"])
            if pure_ids:
                pm = members[members["tracklet_id"].isin(pure_ids)].merge(
                    truth[["candid", "truth_name"]], on="candid")
                counts = pm.groupby("truth_name").size()
                for name in counts[counts >= 2].index:
                    first_ready.setdefault(name, float(t))
        rows.append({"time_jd": float(t), "received": n_recv, "candidates": len(cands),
                     "tracklets": n_tracks, "compute_s": compute})
    updates = pd.DataFrame(rows)

    # intrinsic latency: when did each object's first and second candidate exposures arrive?
    cset = set(candidates.select_candidates(blind, **cand_params)["candid"])
    known = full[full["truth_known"] & full["candid"].isin(cset)]
    ready_rows = []
    for name, g in known.groupby("truth_name"):
        g = g.drop_duplicates("pid").sort_values("jd")
        if len(g) < 2:
            continue
        t1 = float(g["jd"].iloc[0]) + alert_delay_min / 1440.0
        t2 = float(g["jd"].iloc[1]) + alert_delay_min / 1440.0
        ready_rows.append({
            "truth_name": name, "t_first": t1, "t_second": t2,
            "intrinsic_min": (t2 - t1) * 1440.0,
            "t_ready": first_ready.get(name, np.nan),
            "after_second_min": (first_ready[name] - t2) * 1440.0 if name in first_ready else np.nan,
            "total_min": (first_ready[name] - t1) * 1440.0 if name in first_ready else np.nan,
            "n_exposures": len(g)})
    return updates, pd.DataFrame(ready_rows)
