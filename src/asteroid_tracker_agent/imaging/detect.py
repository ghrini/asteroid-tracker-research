"""Find sources in one picture: background, detection, centroids, junk rejection.

Method: subtract a smooth background (tile medians), smooth with the seeing to boost faint point
sources, keep connected pixels above `nsigma` times the smoothed noise, and measure each source on the
unsmoothed image. Centroids use a Gaussian-weighted window for round sources and the flux-weighted
centre of the whole footprint for streaks, so a moving object's centroid is its mid-exposure position.
Sharp sources (hot pixels, cosmic rays) are flagged by the fraction of their flux in the brightest pixel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage


@dataclass(frozen=True)
class DetectConfig:
    nsigma: float = 5.0
    min_pixels: int = 5
    tile_px: int = 64                 # background tile size
    edge_px: int = 6                  # ignore sources this close to the border
    max_peak_fraction: float = 0.5    # brightest pixel holding more of the flux than this = sharp junk
    streak_elongation: float = 1.8    # above this axis ratio a source is measured as a streak


def robust_sigma(values) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def background(data: np.ndarray, tile_px: int = 64) -> np.ndarray:
    """Smooth background from sigma-clipped tile medians, interpolated back to full size."""
    ny, nx = data.shape
    ty, tx = max(1, ny // tile_px), max(1, nx // tile_px)
    grid = np.empty((ty, tx))
    for j in range(ty):
        for i in range(tx):
            tile = data[j * ny // ty:(j + 1) * ny // ty, i * nx // tx:(i + 1) * nx // tx].ravel()
            med, s = np.median(tile), robust_sigma(tile)
            keep = tile[np.abs(tile - med) < 3 * s] if s > 0 else tile
            grid[j, i] = np.median(keep) if keep.size else med
    grid = ndimage.median_filter(grid, size=3, mode="nearest")
    return ndimage.zoom(grid, (ny / ty, nx / tx), order=1, mode="nearest")[:ny, :nx]


def detect(data: np.ndarray, fwhm_px: float, cfg: DetectConfig | None = None, gain: float = 1.0,
           return_image: bool = False):
    """Sources with x, y (0-based pixels), flux (counts), snr, elongation, sharp flag, streak flag.
    With `return_image`, also returns the background-subtracted image (for later re-measurement)."""
    cfg = cfg or DetectConfig()
    bkg = background(data, cfg.tile_px)
    sub = data - bkg
    table = _detect_on(sub, fwhm_px, cfg, gain)
    return (table, sub) if return_image else table


def windowed_centroid(img: np.ndarray, x: float, y: float, sigma_px: float, iterations: int = 10,
                      max_shift_px: float | None = None):
    """Gaussian-weighted centroid around (x, y), iterated (the usual way to centre a point source).
    Returns (x, y, ok). If there is no light to centre on, or the centre wanders further than
    `max_shift_px` (default 3 sigma), it stops and returns the starting point with ok=False."""
    ny, nx = img.shape
    r = 3.0 * sigma_px + 1.0
    x_start, y_start = x, y
    limit = max_shift_px if max_shift_px is not None else 3.0 * sigma_px
    for _ in range(iterations):
        x0, x1 = int(max(np.floor(x - 2 * r), 0)), int(min(np.ceil(x + 2 * r) + 1, nx))
        y0, y1 = int(max(np.floor(y - 2 * r), 0)), int(min(np.ceil(y + 2 * r) + 1, ny))
        if x1 <= x0 or y1 <= y0:
            return x_start, y_start, False
        wy, wx = np.mgrid[y0:y1, x0:x1]
        w = np.exp(-0.5 * ((wx - x) ** 2 + (wy - y) ** 2) / sigma_px ** 2) * np.clip(img[y0:y1, x0:x1], 0, None)
        sw = w.sum()
        if sw <= 0:
            return x_start, y_start, False
        nxn, nyn = float((w * wx).sum() / sw), float((w * wy).sum() / sw)
        if np.hypot(nxn - x_start, nyn - y_start) > limit:
            return x_start, y_start, False
        done = abs(nxn - x) < 1e-4 and abs(nyn - y) < 1e-4
        x, y = nxn, nyn
        if done:
            break
    return x, y, True


def gaussian_model(shape, xs, ys, fluxes, sigma_px) -> np.ndarray:
    """Image of Gaussian point sources (used to remove known stars before measuring a blend)."""
    model = np.zeros(shape)
    r = int(np.ceil(4 * sigma_px))
    ny, nx = shape
    for x, y, f in zip(xs, ys, fluxes, strict=True):
        x0, y0 = round(float(x)), round(float(y))
        gx = np.arange(max(x0 - r, 0), min(x0 + r + 1, nx))
        gy = np.arange(max(y0 - r, 0), min(y0 + r + 1, ny))
        if len(gx) and len(gy):
            model[np.ix_(gy, gx)] += f * np.outer(np.exp(-0.5 * ((gy - y) / sigma_px) ** 2),
                                                  np.exp(-0.5 * ((gx - x) / sigma_px) ** 2)) / (2 * np.pi * sigma_px ** 2)
    return model


def _detect_on(sub: np.ndarray, fwhm_px: float, cfg: DetectConfig, gain: float) -> pd.DataFrame:
    noise = robust_sigma(sub)
    sigma_px = fwhm_px / 2.3548
    smooth = ndimage.gaussian_filter(sub, sigma_px)
    smooth_noise = robust_sigma(smooth)
    labels, n = ndimage.label(smooth > cfg.nsigma * smooth_noise)
    if n == 0:
        return pd.DataFrame(columns=["x", "y", "flux", "snr", "peak_fraction", "elongation", "npix", "sharp", "streak",
                                     "x_iso", "y_iso"])
    slices = ndimage.find_objects(labels)
    ny, nx = sub.shape
    yy_all, xx_all = np.indices(sub.shape)
    rows = []
    for lab, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        mask = labels[sl] == lab
        npix = int(mask.sum())
        if npix < cfg.min_pixels:
            continue
        cut = np.where(mask, sub[sl], 0.0)
        pos = np.clip(cut, 0, None)
        total = float(pos.sum())
        if total <= 0:
            continue
        yy, xx = yy_all[sl], xx_all[sl]
        x_iso, y_iso = float((pos * xx).sum() / total), float((pos * yy).sum() / total)
        # second moments of the footprint -> elongation
        mxx = float((pos * (xx - x_iso) ** 2).sum() / total)
        myy = float((pos * (yy - y_iso) ** 2).sum() / total)
        mxy = float((pos * (xx - x_iso) * (yy - y_iso)).sum() / total)
        tr, det = mxx + myy, mxx * myy - mxy ** 2
        disc = np.sqrt(max(tr * tr / 4 - det, 0.0))
        l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-6)
        elong = float(np.sqrt(l1 / l2))
        streak = elong > cfg.streak_elongation
        if streak:
            x, y = x_iso, y_iso
        else:   # Gaussian-weighted centroid on the unsmoothed image (falls back to the footprint centre)
            x, y, _ = windowed_centroid(sub, x_iso, y_iso, sigma_px)
        if not (cfg.edge_px <= x < nx - cfg.edge_px and cfg.edge_px <= y < ny - cfg.edge_px):
            continue
        # flux: aperture of 2 FWHM radius for round sources, the footprint grown by 2 px for streaks
        if streak:
            grown = ndimage.binary_dilation(labels == lab, iterations=2)
            ap = grown
        else:
            ap = (xx_all - x) ** 2 + (yy_all - y) ** 2 <= (2.0 * fwhm_px) ** 2
        flux = float(sub[ap].sum())
        n_ap = int(ap.sum())
        var = max(flux, 0.0) / max(gain, 1e-9) + n_ap * noise ** 2
        snr = flux / np.sqrt(var) if var > 0 else 0.0
        peak = float(sub[sl][mask].max())
        peak_fraction = peak / flux if flux > 0 else 1.0
        rows.append({"x": x, "y": y, "flux": flux, "snr": float(snr), "peak_fraction": peak_fraction,
                     "elongation": elong, "npix": npix, "sharp": bool(peak_fraction > cfg.max_peak_fraction),
                     "streak": bool(streak), "x_iso": x_iso, "y_iso": y_iso})
    return pd.DataFrame(rows)
