"""Stage 3: link across the two nights of a block (blind, deterministic).

Inputs per night: the candidates and the within-night tracklets. Each night is reduced to
"objects": a tracklet (with a fitted velocity) or a single unlinked detection (no velocity).

A link joins a tracklet on one night to an object (tracklet or single) on the other:
- the tracklet's straight-line motion is extrapolated to the other object's time (forward for the
  first night, backward for the second);
- accepted if the other object is within a tolerance of the prediction:
      tol = tol_base + curv_frac * predicted_displacement + n_sigma * sigma_v * |dt|
  (measured on real asteroids one day apart: residual 30" median, 70" at 99%, mostly path
  curvature from Earth's motion; sigma_v is the velocity uncertainty from the tracklet's arc,
  large for arcs under ~15 minutes);
- tracklet-to-tracklet links must also have compatible velocities.
Single-to-single links are not attempted (no velocity: the search area would be a degree wide).
Links are resolved greedily, best first, one link per object.

Nothing here reads labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from asteroid_tracker_agent.pipeline.blind import assert_blind
from asteroid_tracker_agent.utils.geometry import (
    angular_sep_arcsec,
    offset_to_sky,
    sky_offsets_arcsec,
)

DEFAULT_PARAMS = {
    "dt_min_days": 0.25, "dt_max_days": 3.0,     # allowed gap between the two objects
    "tol_base_arcsec": 40.0, "curv_frac": 0.15, "n_sigma": 3.0,
    "sigma_arcsec": 0.8,                          # per-detection astrometric scatter
    "v_tol_frac": 0.35, "v_tol_base": 60.0,       # velocity compatibility (arcsec/day)
}


# Presets mirror the within-night ones (tracklets.PRESETS). Frozen on the tune blocks (2026-10-20):
# sweeps showed recall (96.5%) is insensitive to the tolerances while purity is not (wrong links
# 807 -> 304 with the tight set, recall 96.4%). The tight set is tuned on slow main-belt asteroids,
# which curve little; fast near-Earth movers curve more, so the wide preset keeps the generous
# defaults.
PRESETS = {
    "narrow": {**DEFAULT_PARAMS, "tol_base_arcsec": 20.0, "curv_frac": 0.05, "n_sigma": 2.0,
               "v_tol_frac": 0.2},
    "wide": dict(DEFAULT_PARAMS),
}


def build_objects(cands: pd.DataFrame, members: pd.DataFrame, sigma_arcsec: float = 0.8):
    """One row per object (tracklet or single detection) with reference time/position/velocity."""
    assert_blind(cands)
    cands = cands.set_index("candid", drop=False)
    in_track = set(members["candid"])
    rows = []
    for tid, g in members.groupby("tracklet_id"):
        d = cands.loc[g["candid"].to_numpy()].sort_values("jd")
        t = d["jd"].to_numpy(float)
        ra0, dec0 = float(d["ra"].mean()), float(d["dec"].mean())
        x, y = sky_offsets_arcsec(d["ra"].to_numpy(), d["dec"].to_numpy(), ra0, dec0)
        t_ref = float(t.mean())
        dt = t - t_ref
        denom = float((dt ** 2).sum())
        vx = float((dt * (x - x.mean())).sum() / denom)  # arcsec/day
        vy = float((dt * (y - y.mean())).sum() / denom)
        rows.append({"kind": "tracklet", "ref_jd": t_ref, "ra": ra0 + 0.0, "dec": dec0,
                     "x0": float(x.mean()), "y0": float(y.mean()), "vx": vx, "vy": vy,
                     "sigma_v": sigma_arcsec / np.sqrt(denom), "candids": tuple(d["candid"])})
    singles = cands.loc[~cands.index.isin(in_track)]
    for r in singles.itertuples():
        rows.append({"kind": "single", "ref_jd": float(r.jd), "ra": float(r.ra), "dec": float(r.dec),
                     "x0": 0.0, "y0": 0.0, "vx": np.nan, "vy": np.nan, "sigma_v": np.nan,
                     "candids": (r.candid,)})
    return pd.DataFrame(rows)


def _predict(obj, t):
    """Position (ra, dec) of tracklet object(s) at time(s) t, by straight-line motion."""
    dt = np.asarray(t, float) - obj["ref_jd"]
    ra_ref, dec_ref = obj["ra"], obj["dec"]
    return offset_to_sky(ra_ref, dec_ref, obj["x0"] + obj["vx"] * dt, obj["y0"] + obj["vy"] * dt)


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def _candidate_links(src: pd.DataFrame, dst: pd.DataFrame, p: dict):
    """Every acceptable link from a tracklet in `src` to an object in `dst`.

    Returns a list of (score, src_position, dst_position); score = residual / tolerance, so lower
    is better. Both frames must have a default RangeIndex (positions equal labels).
    """
    tr = src[src["kind"] == "tracklet"]
    if tr.empty or dst.empty:
        return []
    t_nom = float(dst["ref_jd"].median())
    # destination points at the nominal time (tracklets propagated along their own motion)
    ra_d = dst["ra"].to_numpy(float).copy()
    dec_d = dst["dec"].to_numpy(float).copy()
    for k in np.flatnonzero((dst["kind"] == "tracklet").to_numpy()):
        ra_d[k], dec_d[k] = (np.asarray(v).item() for v in _predict(dst.iloc[k], t_nom))
    tree = cKDTree(_unit(ra_d, dec_d))
    spread = float(np.abs(dst["ref_jd"].to_numpy() - t_nom).max())
    out = []
    for i, a in tr.iterrows():
        dt_nom = t_nom - a["ref_jd"]
        if not (p["dt_min_days"] <= abs(dt_nom) <= p["dt_max_days"] + spread):
            continue
        speed = float(np.hypot(a["vx"], a["vy"]))
        radius = (p["tol_base_arcsec"] + p["curv_frac"] * speed * abs(dt_nom)
                  + p["n_sigma"] * a["sigma_v"] * abs(dt_nom) + speed * spread) / 3600.0
        ra_p, dec_p = (np.asarray(v).item() for v in _predict(a, t_nom))
        chord = 2 * np.sin(np.radians(radius) / 2)
        for j in tree.query_ball_point(_unit(ra_p, dec_p)[0], chord):
            b = dst.iloc[j]
            dt = b["ref_jd"] - a["ref_jd"]
            if not (p["dt_min_days"] <= abs(dt) <= p["dt_max_days"]):
                continue
            rp, dp = (np.asarray(v).item() for v in _predict(a, b["ref_jd"]))
            resid = float(angular_sep_arcsec(rp, dp, b["ra"], b["dec"]))
            tol = (p["tol_base_arcsec"] + p["curv_frac"] * speed * abs(dt)
                   + p["n_sigma"] * a["sigma_v"] * abs(dt))
            if b["kind"] == "tracklet":
                dv = float(np.hypot(a["vx"] - b["vx"], a["vy"] - b["vy"]))
                vtol = (p["n_sigma"] * np.hypot(a["sigma_v"], b["sigma_v"])
                        + p["v_tol_frac"] * speed + p["v_tol_base"])
                if dv > vtol:
                    continue
                tol += p["n_sigma"] * b["sigma_v"] * abs(dt)
            if resid <= tol:
                out.append((resid / tol, int(i), int(j)))
    return out


def link_block(cands_a, members_a, cands_b, members_b, **params) -> pd.DataFrame:
    """Link two nights. Returns a long table: link_id, candid, side ('A'/'B'), kind, score.

    Night A is the earlier night. Links are found by extrapolating A's tracklets forward and B's
    tracklets backward; the best link wins, one link per object.
    """
    p = {**DEFAULT_PARAMS, **params}
    A = build_objects(cands_a, members_a, p["sigma_arcsec"])
    B = build_objects(cands_b, members_b, p["sigma_arcsec"])
    pairs = [(score, i, j) for score, i, j in _candidate_links(A, B, p)]
    pairs += [(score, j, i) for score, i, j in _candidate_links(B, A, p)]  # (B tracklet -> A object)
    pairs.sort()
    used_a, used_b, chosen = set(), set(), []
    for score, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        chosen.append((i, j, score))
    rows = []
    for link_id, (i, j, score) in enumerate(chosen):
        for side, obj in (("A", A.iloc[i]), ("B", B.iloc[j])):
            rows.extend((link_id, c, side, obj["kind"], score) for c in obj["candids"])
    return pd.DataFrame(rows, columns=["link_id", "candid", "side", "kind", "score"])
