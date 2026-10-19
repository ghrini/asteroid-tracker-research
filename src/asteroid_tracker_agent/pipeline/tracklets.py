"""Stage 2: within-night tracklet linking (blind, deterministic, no LLM).

A tracklet is a set of detections from different exposures of one night that move consistently.
Method (MOPS-style, simplified):
1. Edges: all pairs of candidates from different exposures with a time gap in [dt_min, dt_max]
   minutes, an angular rate in [rate_min, rate_max] deg/day, and a displacement of at least
   sep_min_arcsec (so motion is distinguishable from astrometric noise even at short gaps).
   Found with a KD-tree on unit vectors, so cost scales with the number of near neighbours.
2. Triples: edge pairs i->j->k whose third point lies within a tolerance of the straight line
   through the first two. The tolerance grows with the extrapolation lever arm
   (n_sigma * sigma * sqrt(1 + (1+L)^2 + L^2), L = dt2/dt1), because a short first gap makes the
   velocity uncertain. Measured on real asteroids: the residual is 0.31" (median), 1.7" (90%).
3. Triples are accepted greedily from the best residual; a triple that shares two points with an
   existing tracklet extends it, one that conflicts is dropped.
4. Remaining unassigned points are paired greedily one-to-one, best first, scoring edges by
   |log10(rate / rate_prior)| (main-belt prior 0.2 deg/day) and accepting at most `pair_score_max`.

Nothing here reads labels (see blind.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from asteroid_tracker_agent.pipeline.blind import assert_blind

# Frozen on the tune nights (2026-10-19). Sweep results (6 tune nights, object recall / purity):
# initial guess dt 10-240 min, rate <= 1.5: 0.957 / 0.983; the 09-30 night used a ~4-5 h revisit
# cadence, so dt_max 240 -> 300 recovered it; rate_max 1.5 -> 1.0 and sep_min 2" improved purity;
# n_sigma and drb_min barely matter. Final: 0.974 / 0.989.
DEFAULT_PARAMS = {
    "dt_min": 5.0, "dt_max": 300.0,             # minutes between detections of one tracklet
    "rate_min": 0.02, "rate_max": 1.0,          # deg/day
    "sep_min_arcsec": 2.0,                      # a pair must have moved at least this much
    "sigma_arcsec": 0.8, "n_sigma": 3.0,        # triple tolerance
    "tol_floor_arcsec": 3.0,
    "rate_prior": 0.2, "pair_score_max": 1.2,   # pair acceptance: |log10(rate/prior)| <= this
    "use_pairs": True,
}
# Two named variants of the baseline (see docs/PHASE2_BASELINE_REPORT.md):
#   narrow: tuned on known asteroids (mostly slow main-belt); best purity, blind above 1 deg/day.
#   wide:   allows up to 3.5 deg/day for near-Earth-type movers; costs ~3-4 points of purity.
PRESETS = {
    "narrow": dict(DEFAULT_PARAMS),
    "wide": {**DEFAULT_PARAMS, "rate_max": 3.5, "pair_score_max": 1.3},
}
MAX_EDGES = 40_000_000  # safety valve for pathological density


def _unit(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def find_edges(jd, ra, dec, pid, p):
    """Candidate pairs (i earlier than j) with their separation and rate."""
    xyz = _unit(ra, dec)
    max_theta = np.radians(p["rate_max"] * p["dt_max"] / 1440.0)
    pairs = cKDTree(xyz).query_pairs(2 * np.sin(max_theta / 2), output_type="ndarray")
    if len(pairs) > MAX_EDGES:
        raise RuntimeError(f"{len(pairs):,} candidate pairs; reduce dt_max/rate_max or the input")
    if len(pairs) == 0:
        return pd.DataFrame(columns=["i", "j", "dt_min", "rate", "sep"])
    i, j = pairs[:, 0], pairs[:, 1]
    swap = jd[i] > jd[j]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    dt_min = (jd[j] - jd[i]) * 1440.0
    ok = (dt_min >= p["dt_min"]) & (dt_min <= p["dt_max"]) & (pid[i] != pid[j])
    i, j, dt_min = i[ok], j[ok], dt_min[ok]
    cos_sep = np.clip((xyz[i] * xyz[j]).sum(axis=1), -1, 1)
    sep = np.degrees(np.arccos(cos_sep))
    rate = sep / (dt_min / 1440.0)
    ok = ((rate >= p["rate_min"]) & (rate <= p["rate_max"])
          & (sep * 3600.0 >= p["sep_min_arcsec"]))
    return pd.DataFrame({"i": i[ok], "j": j[ok], "dt_min": dt_min[ok], "rate": rate[ok],
                         "sep": sep[ok]})


def _tangent(ra, dec, ra0, dec0):
    """Offsets in arcsec of (ra, dec) from (ra0, dec0) (small-angle tangent plane)."""
    dra = ((ra - ra0 + 180.0) % 360.0) - 180.0
    return dra * np.cos(np.radians(dec0)) * 3600.0, (dec - dec0) * 3600.0


def find_triples(E, jd, ra, dec, p):
    """All i->j->k chains from the edge list whose third point fits the line through the first two."""
    if E.empty:
        return pd.DataFrame(columns=["i", "j", "k", "resid", "tol", "score", "rate"])
    T = E.merge(E, left_on="j", right_on="i", suffixes=("1", "2"))
    T = T[T["j2"] != T["i1"]]
    if T.empty:
        return pd.DataFrame(columns=["i", "j", "k", "resid", "tol", "score", "rate"])
    i, j, k = T["i1"].to_numpy(), T["j1"].to_numpy(), T["j2"].to_numpy()
    xi, yi = _tangent(ra[i], dec[i], ra[j], dec[j])
    xk, yk = _tangent(ra[k], dec[k], ra[j], dec[j])
    dt1 = (jd[j] - jd[i]) * 1440.0
    dt2 = (jd[k] - jd[j]) * 1440.0
    # velocity from i->j, projected forward by dt2 from j (j is the origin)
    px, py = -xi / dt1 * dt2, -yi / dt1 * dt2
    resid = np.hypot(xk - px, yk - py)
    lever = dt2 / dt1
    tol = np.maximum(p["tol_floor_arcsec"],
                     p["n_sigma"] * p["sigma_arcsec"] * np.sqrt(1 + (1 + lever) ** 2 + lever ** 2))
    ok = resid <= tol
    out = pd.DataFrame({"i": i[ok], "j": j[ok], "k": k[ok], "resid": resid[ok], "tol": tol[ok],
                        "rate": T["rate1"].to_numpy()[ok]})
    out["score"] = out["resid"] / out["tol"]
    return out.sort_values(["score", "i", "j", "k"], kind="stable").reset_index(drop=True)


def assemble(triples, E, n, p):
    """Greedy tracklet assembly -> list of lists of node indices."""
    node_track = np.full(n, -1, dtype=np.int64)
    tracks: list[list[int]] = []
    for i, j, k in zip(triples["i"].to_numpy(), triples["j"].to_numpy(), triples["k"].to_numpy(),
                       strict=True):
        owners = {node_track[x] for x in (i, j, k) if node_track[x] >= 0}
        if not owners:
            t = len(tracks)
            tracks.append([i, j, k])
            node_track[[i, j, k]] = t
        elif len(owners) == 1:
            t = next(iter(owners))
            members = [x for x in (i, j, k) if node_track[x] == t]
            new = [x for x in (i, j, k) if node_track[x] < 0]
            if len(members) == 2 and len(new) == 1:  # shares two points: extend the tracklet
                tracks[t].append(new[0])
                node_track[new[0]] = t
        # otherwise conflicting: dropped
    if p["use_pairs"] and not E.empty:
        free = node_track[E["i"].to_numpy()] < 0
        free &= node_track[E["j"].to_numpy()] < 0
        cand = E[free].copy()
        cand["pscore"] = np.abs(np.log10(cand["rate"] / p["rate_prior"]))
        cand = cand[cand["pscore"] <= p["pair_score_max"]].sort_values(
            ["pscore", "i", "j"], kind="stable")
        for i, j in zip(cand["i"].to_numpy(), cand["j"].to_numpy(), strict=True):
            if node_track[i] < 0 and node_track[j] < 0:
                t = len(tracks)
                tracks.append([i, j])
                node_track[[i, j]] = t
    return tracks


def link_night(cands: pd.DataFrame, **params) -> pd.DataFrame:
    """Link one night's candidates. Returns a long table: tracklet_id, candid, n_det, kind.

    `cands` must be blind and contain candid, jd, ra, dec, pid.
    """
    assert_blind(cands)
    p = {**DEFAULT_PARAMS, **params}
    if len(cands) < 2:
        return pd.DataFrame(columns=["tracklet_id", "candid", "n_det", "kind"])
    cands = cands.reset_index(drop=True)
    jd = cands["jd"].to_numpy(float)
    ra = cands["ra"].to_numpy(float)
    dec = cands["dec"].to_numpy(float)
    pid = cands["pid"].to_numpy()
    E = find_edges(jd, ra, dec, pid, p)
    triples = find_triples(E, jd, ra, dec, p)
    tracks = assemble(triples, E, len(cands), p)
    rows = []
    candid = cands["candid"].to_numpy()
    for t, nodes in enumerate(tracks):
        kind = "pair" if len(nodes) == 2 else ("triple" if len(nodes) == 3 else "chain")
        for n_ in nodes:
            rows.append((t, candid[n_], len(nodes), kind))
    return pd.DataFrame(rows, columns=["tracklet_id", "candid", "n_det", "kind"])
