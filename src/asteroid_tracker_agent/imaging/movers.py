"""Find moving objects in a sequence of solved pictures of the same field.

1. Remove everything stationary: detections matching a catalogue star, detections with a counterpart
   at the same sky position in most other pictures (uncatalogued stars, galaxies), and detections at
   the same pixel in most other pictures (hot pixels, which move on the sky when the pointing dithers).
   Sharp junk (cosmic rays, hot pixels) is already flagged by detect.
2. Link what is left: for every pair of candidates in two different pictures, predict straight-line
   motion into the other pictures and collect candidates near the prediction. A tracklet needs
   `min_detections` pictures, a speed inside the allowed range, a total motion clearly larger than the
   position errors, and a small residual from a straight-line fit. Best tracklets are taken first and
   their detections are not reused.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from asteroid_tracker_agent.imaging.projection import radec_to_std


@dataclass(frozen=True)
class LinkConfig:
    catalog_radius_arcsec: float = 2.0
    static_radius_arcsec: float = 1.5
    static_pixel_radius: float = 1.0
    min_detections: int = 3
    min_rate_arcsec_s: float = 0.0015       # about 0.03 deg/day: slower than this looks stationary
    max_rate_arcsec_s: float = 2.0          # about 48 deg/day
    tolerance_arcsec: float = 2.0           # how far from the prediction a detection may lie
    max_rms_arcsec: float = 0.8             # straight-line fit residual allowed for a real mover
    min_motion_sigma: float = 5.0           # total motion must exceed this many position errors
    position_error_arcsec: float = 0.3


def stationary_mask(dets: pd.DataFrame, catalog: pd.DataFrame, n_frames: int, cfg: LinkConfig) -> np.ndarray:
    """True for detections that do not move. `dets` needs frame, ra, dec, x, y."""
    ra0, dec0 = float(dets["ra"].median()), float(dets["dec"].median())
    dxi, deta = radec_to_std(dets["ra"].to_numpy(), dets["dec"].to_numpy(), ra0, dec0)
    cxi, ceta = radec_to_std(catalog["ra"].to_numpy(), catalog["dec"].to_numpy(), ra0, dec0)
    pts = np.column_stack([dxi, deta])
    if "star_like" in dets:     # decided with brightness too (pipeline.separate_known_stars)
        on_star = dets["star_like"].to_numpy(bool)
    else:                       # position only
        d_cat, _ = cKDTree(np.column_stack([cxi, ceta])).query(pts, distance_upper_bound=cfg.catalog_radius_arcsec)
        on_star = np.isfinite(d_cat)
    need = max(2, n_frames - 2)
    frames = dets["frame"].to_numpy()
    sky_tree, pix_tree = cKDTree(pts), cKDTree(dets[["x", "y"]].to_numpy())
    same_sky = np.zeros(len(dets), bool)
    same_pix = np.zeros(len(dets), bool)
    for i, nb in enumerate(sky_tree.query_ball_point(pts, cfg.static_radius_arcsec)):
        same_sky[i] = len({frames[j] for j in nb if frames[j] != frames[i]}) >= need
    for i, nb in enumerate(pix_tree.query_ball_point(dets[["x", "y"]].to_numpy(), cfg.static_pixel_radius)):
        same_pix[i] = len({frames[j] for j in nb if frames[j] != frames[i]}) >= need
    return on_star | same_sky | same_pix


def _fit_line(t, xi, eta):
    a = np.column_stack([np.ones_like(t), t])
    cx, *_ = np.linalg.lstsq(a, xi, rcond=None)
    ce, *_ = np.linalg.lstsq(a, eta, rcond=None)
    res = np.hypot(xi - a @ cx, eta - a @ ce)
    return cx, ce, float(np.sqrt(np.mean(res ** 2)))


def link(dets: pd.DataFrame, catalog: pd.DataFrame, n_frames: int, cfg: LinkConfig | None = None) -> pd.DataFrame:
    """Tracklets: one row per detection (all columns of `dets` kept) plus track_id, rate, position
    angle, fit residual and n_det. `dets` needs frame, jd_mid, ra, dec, x, y, sharp. Returns an empty
    frame if nothing moves."""
    cfg = cfg or LinkConfig()
    extra = ["track_id", "rate_arcsec_s", "pa_deg", "rms_arcsec", "n_det"]
    d = dets[~dets["sharp"]].reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=[*dets.columns, *extra])
    cand = d[~stationary_mask(d, catalog, n_frames, cfg)].reset_index(drop=True)
    if len(cand) < cfg.min_detections:
        return pd.DataFrame(columns=[*dets.columns, *extra])
    ra0, dec0 = float(d["ra"].median()), float(d["dec"].median())
    xi, eta = radec_to_std(cand["ra"].to_numpy(), cand["dec"].to_numpy(), ra0, dec0)
    t = (cand["jd_mid"].to_numpy() - cand["jd_mid"].min()) * 86400.0
    fr = cand["frame"].to_numpy()
    frames = sorted(set(fr))
    by_frame = {f: np.flatnonzero(fr == f) for f in frames}
    tracks = []
    for ai, fa in enumerate(frames):
        for fb in frames[ai + 1:]:
            for i in by_frame[fa]:
                for j in by_frame[fb]:
                    dt = t[j] - t[i]
                    if dt <= 0:
                        continue
                    v = np.array([xi[j] - xi[i], eta[j] - eta[i]]) / dt
                    speed = float(np.hypot(*v))
                    if not cfg.min_rate_arcsec_s <= speed <= cfg.max_rate_arcsec_s:
                        continue
                    members = [i, j]
                    for f in frames:
                        if f in (fa, fb):
                            continue
                        k = by_frame[f]
                        if len(k) == 0:
                            continue
                        px = xi[i] + v[0] * (t[k] - t[i])
                        py = eta[i] + v[1] * (t[k] - t[i])
                        dist = np.hypot(xi[k] - px, eta[k] - py)
                        best = int(np.argmin(dist))
                        if dist[best] <= cfg.tolerance_arcsec:
                            members.append(int(k[best]))
                    if len(members) < cfg.min_detections:
                        continue
                    m = np.array(sorted(members, key=lambda q: t[q]))
                    cx, ce, rms = _fit_line(t[m], xi[m], eta[m])
                    motion = float(np.hypot(cx[1], ce[1]) * (t[m].max() - t[m].min()))
                    if rms > cfg.max_rms_arcsec or motion < cfg.min_motion_sigma * cfg.position_error_arcsec:
                        continue
                    tracks.append((len(m), rms, tuple(m), float(np.hypot(cx[1], ce[1])),
                                   float(np.degrees(np.arctan2(cx[1], ce[1])) % 360.0)))
    # best first: most detections, then smallest residual; no detection used twice
    tracks.sort(key=lambda r: (-r[0], r[1]))
    used, rows, tid = set(), [], 0
    for n, rms, members, speed, pa in tracks:
        if used & set(members):
            continue
        used |= set(members)
        for q in members:
            row = cand.iloc[q].to_dict()
            row.update(track_id=tid, rate_arcsec_s=speed, pa_deg=pa, rms_arcsec=rms, n_det=n)
            rows.append(row)
        tid += 1
    return pd.DataFrame(rows, columns=[*cand.columns, *extra])
