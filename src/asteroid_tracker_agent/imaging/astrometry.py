"""Plate solution: tie a picture's pixels to the sky using a reference star catalogue.

Steps
1. Project detections to the sky with the header's rough pointing, and catalogue stars onto the same
   tangent plane.
2. Find the header's pointing error by offset voting: every (bright detection, bright star) pair votes
   for the shift between them; the most popular shift wins. This tolerates an error of up to
   `max_offset_arcsec` without needing a blind solver.
3. Match detections to stars within a radius, fit the classical 6-parameter linear plate solution
   (pixel x, y -> standard coordinates xi, eta), reject outliers, re-match more tightly, refit.
4. Calibrate magnitudes: zero point = median(catalogue mag + 2.5 log10 flux) over matched stars.

The fitted model, not the header, gives every measured position. The fit residual (rms, arcsec) is the
astrometric quality number to report.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from asteroid_tracker_agent.imaging.frames import Frame
from asteroid_tracker_agent.imaging.projection import radec_to_std, std_to_radec


@dataclass(frozen=True)
class SolveConfig:
    max_offset_arcsec: float = 120.0     # largest header pointing error tolerated
    vote_bin_arcsec: float = 3.0
    n_bright: int = 60                   # brightest detections / stars used for voting
    first_radius_arcsec: float = 6.0
    final_radius_arcsec: float = 2.0
    clip_sigma: float = 3.0
    min_stars: int = 8


@dataclass
class PlateSolution:
    ra0: float                           # tangent point (deg)
    dec0: float
    coeffs: np.ndarray                   # 2x3: [xi; eta] = coeffs @ [x, y, 1]   (arcsec)
    n_stars: int
    rms_arcsec: float
    zero_point: float
    zp_scatter: float
    matched: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)

    def pixel_to_radec(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        xi = self.coeffs[0, 0] * x + self.coeffs[0, 1] * y + self.coeffs[0, 2]
        eta = self.coeffs[1, 0] * x + self.coeffs[1, 1] * y + self.coeffs[1, 2]
        return std_to_radec(xi, eta, self.ra0, self.dec0)

    def radec_to_pixel(self, ra, dec):
        xi, eta = radec_to_std(ra, dec, self.ra0, self.dec0)
        a = self.coeffs[:, :2]
        inv = np.linalg.inv(a)
        u, v = xi - self.coeffs[0, 2], eta - self.coeffs[1, 2]
        return inv[0, 0] * u + inv[0, 1] * v, inv[1, 0] * u + inv[1, 1] * v

    @property
    def scale_arcsec(self) -> float:
        return float(np.sqrt(abs(np.linalg.det(self.coeffs[:, :2]))))

    def mag(self, flux):
        flux = np.asarray(flux, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(flux > 0, self.zero_point - 2.5 * np.log10(flux), np.nan)


class SolveError(RuntimeError):
    pass


def _fit(xy: np.ndarray, std: np.ndarray) -> np.ndarray:
    a = np.column_stack([xy, np.ones(len(xy))])
    coef, *_ = np.linalg.lstsq(a, std, rcond=None)
    return coef.T                                    # 2x3


def solve(frame: Frame, sources: pd.DataFrame, catalog: pd.DataFrame, cfg: SolveConfig | None = None) -> PlateSolution:
    """Plate solution for one picture. `sources` from detect.detect (junk already removed or not)."""
    cfg = cfg or SolveConfig()
    src = sources[~sources.get("sharp", False)].copy() if len(sources) else sources
    if len(src) < cfg.min_stars:
        raise SolveError(f"only {len(src)} usable detections")
    ra0, dec0 = frame.ra0, frame.dec0
    # detections on the tangent plane through the header guess
    gra, gdec = frame.guess_pixel_to_radec(src["x"].to_numpy(), src["y"].to_numpy())
    dxi, deta = radec_to_std(gra, gdec, ra0, dec0)
    cxi, ceta = radec_to_std(catalog["ra"].to_numpy(), catalog["dec"].to_numpy(), ra0, dec0)
    cat_std = np.column_stack([cxi, ceta])
    det_std = np.column_stack([dxi, deta])

    # 2. offset voting with the brightest objects on both sides
    bd = det_std[np.argsort(-src["flux"].to_numpy())[:cfg.n_bright]]
    bc = cat_std[np.argsort(catalog["mag"].to_numpy())[:int(cfg.n_bright * 1.5)]]
    diff = (bc[None, :, :] - bd[:, None, :]).reshape(-1, 2)
    diff = diff[np.all(np.abs(diff) <= cfg.max_offset_arcsec, axis=1)]
    if len(diff) == 0:
        raise SolveError("no detection-star pairs within the allowed pointing error")
    nb = int(np.ceil(2 * cfg.max_offset_arcsec / cfg.vote_bin_arcsec))
    hist, ex, ey = np.histogram2d(diff[:, 0], diff[:, 1], bins=nb,
                                  range=[[-cfg.max_offset_arcsec, cfg.max_offset_arcsec]] * 2)
    hist = hist + np.roll(hist, 1, 0) + np.roll(hist, 1, 1) + np.roll(np.roll(hist, 1, 0), 1, 1)  # bin-edge tolerance
    i, j = np.unravel_index(np.argmax(hist), hist.shape)
    guess = np.array([ex[i], ey[j]])
    near = diff[np.all(np.abs(diff - guess) <= 2 * cfg.vote_bin_arcsec, axis=1)]
    shift = np.median(near, axis=0) if len(near) else guess

    # 3. match, fit, clip, re-match tighter, refit
    tree = cKDTree(cat_std)
    xy = src[["x", "y"]].to_numpy()
    model_std = det_std + shift
    coef = None
    for radius in (cfg.first_radius_arcsec, cfg.final_radius_arcsec, cfg.final_radius_arcsec):
        d, idx = tree.query(model_std, distance_upper_bound=radius)
        ok = np.isfinite(d)
        # one catalogue star may match only one detection: keep the closest
        order = np.argsort(d)
        used, keep = set(), np.zeros(len(d), bool)
        for k in order:
            if ok[k] and idx[k] not in used:
                used.add(idx[k])
                keep[k] = True
        if keep.sum() < cfg.min_stars:
            raise SolveError(f"only {int(keep.sum())} stars matched within {radius:.1f} arcsec")
        sel = np.flatnonzero(keep)
        for _ in range(5):
            coef = _fit(xy[sel], cat_std[idx[sel]])
            res = cat_std[idx[sel]] - (np.column_stack([xy[sel], np.ones(len(sel))]) @ coef.T)
            r = np.hypot(res[:, 0], res[:, 1])
            s = 1.4826 * np.median(r) / 0.8326 if len(r) else 0.0    # robust per-axis sigma of a 2-D offset
            good = r <= max(cfg.clip_sigma * s, 1e-6)
            if good.all() or good.sum() < cfg.min_stars:
                break
            sel = sel[good]
        model_std = np.column_stack([xy, np.ones(len(xy))]) @ coef.T
    a = np.column_stack([xy[sel], np.ones(len(sel))])
    res = cat_std[idx[sel]] - a @ coef.T
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)) / 2.0))   # per axis
    m = src.iloc[sel].copy()
    m["cat_ra"] = catalog["ra"].to_numpy()[idx[sel]]
    m["cat_dec"] = catalog["dec"].to_numpy()[idx[sel]]
    m["cat_mag"] = catalog["mag"].to_numpy()[idx[sel]]
    m["res_xi"], m["res_eta"] = res[:, 0], res[:, 1]
    good_flux = m["flux"] > 0
    zps = m.loc[good_flux, "cat_mag"] + 2.5 * np.log10(m.loc[good_flux, "flux"])
    zp, zp_s = float(np.median(zps)), float(1.4826 * np.median(np.abs(zps - np.median(zps))))
    return PlateSolution(ra0, dec0, coef, len(sel), rms, zp, zp_s, m)
