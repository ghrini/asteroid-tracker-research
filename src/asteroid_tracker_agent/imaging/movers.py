"""Find moving objects in a sequence of solved pictures of the same field.

1. Remove everything stationary: detections that are a catalogue star, detections with a counterpart at
   the same sky position in most other pictures (uncatalogued stars, galaxies), and detections at the same
   pixel in most other pictures (hot pixels, which move on the sky when the pointing dithers). "Most" also
   means spread over most of the sequence's time span: a slow mover has counterparts in its neighbouring
   pictures only (in a short sequence that was enough to throw away an asteroid's middle detections). Sharp junk
   (cosmic rays, hot pixels) is already flagged by detect.
2. Link what is left: for every pair of candidates in two different pictures, predict straight-line motion
   into the other pictures and collect candidates near the prediction. A tracklet is accepted only if
   - it has at least `min_detections` detections at `min_epochs` distinct times, where two detections
     count as one time when the object did not move measurably between them;
   - a straight-line fit agrees with each detection's own position error (chi-square test; the worst
     detection is dropped and the fit retried while enough remain);
   - it was detected in at least `min_detection_fraction` of the solved pictures in which its fitted path
     lies inside the picture;
   - its speed is in the allowed range and its total motion is clearly larger than the position errors;
   - if it has only `min_detections` detections, every one is clearly significant (`min_snr_minimal_track`);
   - it is not made only of star-subtracted ("blend-corrected") detections next to one catalogue star.
   Best tracklets are taken first and their detections are not reused.

Each rule answers a false mover seen on real ZTF pictures (docs/IMAGING_REPORT.md): two detections a minute
apart plus one far away always fit a straight line, so such a triple confirms nothing; faint sources seen in
only some filters lined up by chance in half of the pictures; three faint detections lined up by chance at a
fast rate that crosses the picture in three frames; and the imperfectly subtracted light of a bright double
star wandered by a few arcsec and looked like a slow mover.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import chi2

from asteroid_tracker_agent.imaging.projection import radec_to_std, std_to_radec


@dataclass(frozen=True)
class LinkConfig:
    catalog_radius_arcsec: float = 2.0
    static_radius_arcsec: float = 1.5
    static_pixel_radius: float = 1.0
    static_span_fraction: float = 0.75     # ...and it must stay there over this share of the sequence's time span
    min_detections: int = 3
    min_epochs: int = 3                     # motion must be seen at this many distinct times
    epoch_sigma: float = 2.0                # ...where "distinct" = moved more than this many combined errors
    min_detection_fraction: float = 0.6     # detected in this share of the pictures its path crosses
    min_rate_arcsec_s: float = 0.0015       # about 0.03 deg/day: slower than this looks stationary
    max_rate_arcsec_s: float = 2.0          # about 48 deg/day
    tolerance_arcsec: float = 2.0           # how far from the prediction a detection may lie
    max_rms_arcsec: float = 0.8             # absolute cap on the straight-line fit residual
    chi2_p: float = 1e-3                    # straight-line test: chance of rejecting a real mover if the errors are right
    sigma_scale: float = 1.5                # per-detection errors are inflated by this first (real errors run larger than estimated)
    min_sigma_arcsec: float = 0.05
    min_motion_sigma: float = 5.0           # total motion must exceed this many position errors
    position_error_arcsec: float = 0.3      # used when detections carry no sigma_arcsec
    min_snr_minimal_track: float = 8.0      # a track with only min_detections detections needs every one this significant
    star_neighbourhood_arcsec: float = 6.0  # a track of blend-corrected detections all this close to one star is that star
    edge_px: float = 8.0                    # a predicted position this close to the border does not count as "inside"


@dataclass(frozen=True)
class Coverage:
    """Where and when one picture looked: its mid-exposure time, plate solution and image shape."""
    jd_mid: float
    solution: object | None                 # PlateSolution, or None if the picture could not be solved
    shape: tuple[int, int]


def count_epochs(times, speed: float, sigma, k: float) -> int:
    """Distinct times along a track. Detections are taken in time order; a new epoch starts when the object
    has moved more than `k` combined position errors since the first detection of the current epoch."""
    order = np.argsort(np.asarray(times, float))
    t, s = np.asarray(times, float)[order], np.asarray(sigma, float)[order]
    if not len(t):
        return 0
    epochs, start = 1, 0
    for j in range(1, len(t)):
        if speed * (t[j] - t[start]) > k * math.hypot(s[start], s[j]):
            epochs, start = epochs + 1, j
    return epochs


def stationary_mask(dets: pd.DataFrame, catalog: pd.DataFrame, n_frames: int, cfg: LinkConfig) -> np.ndarray:
    """True for detections that do not move. `dets` needs frame, ra, dec, x, y."""
    ra0, dec0 = float(dets["ra"].median()), float(dets["dec"].median())
    dxi, deta = radec_to_std(dets["ra"].to_numpy(), dets["dec"].to_numpy(), ra0, dec0)
    cxi, ceta = radec_to_std(catalog["ra"].to_numpy(), catalog["dec"].to_numpy(), ra0, dec0)
    pts = np.column_stack([dxi, deta])
    if "star_like" in dets:     # decided with position, brightness and star subtraction (pipeline.separate_known_stars)
        on_star = dets["star_like"].to_numpy(bool)
    else:                       # position only
        d_cat, _ = cKDTree(np.column_stack([cxi, ceta])).query(pts, distance_upper_bound=cfg.catalog_radius_arcsec)
        on_star = np.isfinite(d_cat)
    need = max(2, n_frames - 2)
    frames = dets["frame"].to_numpy()
    t = dets["jd_mid"].to_numpy(float) if "jd_mid" in dets else frames.astype(float)
    min_span = cfg.static_span_fraction * float(t.max() - t.min())

    def stays(i, nb) -> bool:
        """Counterparts in enough other pictures, spread over most of the sequence. A slow mover has
        counterparts only in the neighbouring pictures, a star from the first picture to the last."""
        others = [j for j in nb if frames[j] != frames[i]]
        if len({frames[j] for j in others}) < need:
            return False
        times = [t[i], *(t[j] for j in others)]
        return max(times) - min(times) >= min_span

    sky_tree, pix_tree = cKDTree(pts), cKDTree(dets[["x", "y"]].to_numpy())
    same_sky = np.array([stays(i, nb) for i, nb in enumerate(sky_tree.query_ball_point(pts, cfg.static_radius_arcsec))],
                        bool).reshape(-1)
    same_pix = np.array([stays(i, nb) for i, nb in enumerate(
        pix_tree.query_ball_point(dets[["x", "y"]].to_numpy(), cfg.static_pixel_radius))], bool).reshape(-1)
    return on_star | same_sky | same_pix


def _fit_line(t, xi, eta):
    a = np.column_stack([np.ones_like(t), t])
    cx, *_ = np.linalg.lstsq(a, xi, rcond=None)
    ce, *_ = np.linalg.lstsq(a, eta, rcond=None)
    res = np.hypot(xi - a @ cx, eta - a @ ce)
    return cx, ce, float(np.sqrt(np.mean(res ** 2))), res


def _accept(m, t, xi, eta, sig, cfg: LinkConfig):
    """Straight-line test with outlier removal. Returns (members, cx, ce, rms) or None."""
    m = np.array(sorted(m, key=lambda q: t[q]))
    while len(m) >= cfg.min_detections:
        cx, ce, rms, res = _fit_line(t[m], xi[m], eta[m])
        if count_epochs(t[m], float(np.hypot(cx[1], ce[1])), sig[m], cfg.epoch_sigma) < cfg.min_epochs:
            return None
        z2 = (res / sig[m]) ** 2
        dof = 2 * (len(m) - 2)
        if z2.sum() <= (chi2.isf(cfg.chi2_p, dof) if dof > 0 else 0.0) and rms <= cfg.max_rms_arcsec:
            return m, cx, ce, rms
        m = np.delete(m, int(np.argmax(z2)))
    return None


def _expected_pictures(cx, ce, jd0: float, ra0: float, dec0: float, coverage: list[Coverage], edge: float) -> int:
    """How many solved pictures the fitted path crosses (predicted position inside the picture)."""
    n = 0
    for c in coverage:
        if c.solution is None:
            continue
        tt = (c.jd_mid - jd0) * 86400.0
        ra, dec = std_to_radec(cx[0] + cx[1] * tt, ce[0] + ce[1] * tt, ra0, dec0)
        x, y = c.solution.radec_to_pixel(ra, dec)
        ny, nx = c.shape
        n += bool(edge <= float(x) < nx - edge and edge <= float(y) < ny - edge)
    return n


def link(dets: pd.DataFrame, catalog: pd.DataFrame, n_frames: int, cfg: LinkConfig | None = None,
         coverage: list[Coverage] | None = None) -> pd.DataFrame:
    """Tracklets: one row per detection (all columns of `dets` kept) plus track_id, rate, position
    angle, fit residual and n_det. `dets` needs frame, jd_mid, ra, dec, x, y, sharp (and uses sigma_arcsec,
    star_like and blend_corrected when present). `coverage` (one entry per picture) lets the detection-share
    rule count the pictures a path crosses; without it, pictures between the first and last detection count.
    Returns an empty frame if nothing moves."""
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
    jd0 = float(cand["jd_mid"].min())
    t = (cand["jd_mid"].to_numpy() - jd0) * 86400.0
    sig = (cand["sigma_arcsec"].to_numpy(float) if "sigma_arcsec" in cand
           else np.full(len(cand), cfg.position_error_arcsec))
    sig = np.maximum(np.nan_to_num(sig, nan=cfg.position_error_arcsec), cfg.min_sigma_arcsec) * cfg.sigma_scale
    blend = cand["blend_corrected"].to_numpy(bool) if "blend_corrected" in cand else np.zeros(len(cand), bool)
    snr = cand["snr"].to_numpy(float) if "snr" in cand else np.full(len(cand), np.inf)
    cxi, ceta = radec_to_std(catalog["ra"].to_numpy(), catalog["dec"].to_numpy(), ra0, dec0)
    star_tree = cKDTree(np.column_stack([cxi, ceta])) if len(catalog) else None
    frame_jd = d.groupby("frame")["jd_mid"].first()
    fr = cand["frame"].to_numpy()
    frames = sorted(set(fr))
    by_frame = {f: np.flatnonzero(fr == f) for f in frames}

    def stuck_to_one_star(m) -> bool:
        if star_tree is None or not blend[m].all():
            return False
        common = None
        for q in m:
            near = set(star_tree.query_ball_point([xi[q], eta[q]], cfg.star_neighbourhood_arcsec))
            common = near if common is None else common & near
            if not common:
                return False
        return True

    def detected_share_ok(m, cx, ce) -> bool:
        if coverage is not None:
            expected = _expected_pictures(cx, ce, jd0, ra0, dec0, coverage, cfg.edge_px)
        else:
            lo, hi = cand["jd_mid"].iloc[m].min(), cand["jd_mid"].iloc[m].max()
            expected = int(((frame_jd >= lo) & (frame_jd <= hi)).sum())
        return len(m) >= math.ceil(cfg.min_detection_fraction * max(expected, len(m)) - 1e-9)

    tracks, seen = [], set()
    for ai, fa in enumerate(frames):
        for fb in frames[ai + 1:]:
            for i in by_frame[fa]:
                for j in by_frame[fb]:
                    dt = t[j] - t[i]
                    if dt <= 0:
                        continue
                    v = np.array([xi[j] - xi[i], eta[j] - eta[i]]) / dt
                    if not cfg.min_rate_arcsec_s <= float(np.hypot(*v)) <= cfg.max_rate_arcsec_s:
                        continue
                    members = [i, j]
                    for f in frames:
                        if f in (fa, fb):
                            continue
                        k = by_frame[f]
                        px = xi[i] + v[0] * (t[k] - t[i])
                        py = eta[i] + v[1] * (t[k] - t[i])
                        dist = np.hypot(xi[k] - px, eta[k] - py)
                        best = int(np.argmin(dist))
                        if dist[best] <= cfg.tolerance_arcsec:
                            members.append(int(k[best]))
                    if len(members) < cfg.min_detections:
                        continue
                    ok = _accept(members, t, xi, eta, sig, cfg)
                    if ok is None:
                        continue
                    m, cx, ce, rms = ok
                    key = tuple(int(q) for q in m)
                    if key in seen:
                        continue
                    seen.add(key)
                    speed = float(np.hypot(cx[1], ce[1]))
                    motion = speed * (t[m].max() - t[m].min())
                    if not cfg.min_rate_arcsec_s <= speed <= cfg.max_rate_arcsec_s \
                            or motion < cfg.min_motion_sigma * cfg.position_error_arcsec \
                            or (len(m) <= cfg.min_detections and (snr[m] < cfg.min_snr_minimal_track).any()) \
                            or stuck_to_one_star(m) or not detected_share_ok(m, cx, ce):
                        continue
                    tracks.append((len(m), rms, key, speed, float(np.degrees(np.arctan2(cx[1], ce[1])) % 360.0)))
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
