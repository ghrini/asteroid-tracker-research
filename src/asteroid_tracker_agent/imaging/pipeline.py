"""Run the picture-to-measurement chain on a sequence of pictures and write the results.

Outputs, per detection of every moving object:
- measurements.csv: plain columns for any software (UTC mid-exposure time, RA/Dec in degrees,
  uncertainty, magnitude, rate);
- report.psv: ADES (MPC format) rows. This is a TEST file: it is never sent anywhere, the station code
  is a placeholder until an observatory code exists, and every report must be reviewed by a person
  before any submission.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from asteroid_tracker_agent.imaging.astrometry import PlateSolution, SolveConfig, SolveError, solve
from asteroid_tracker_agent.imaging.detect import DetectConfig, detect
from asteroid_tracker_agent.imaging.frames import Frame
from asteroid_tracker_agent.imaging.movers import LinkConfig, link
from asteroid_tracker_agent.pipeline import ades


@dataclass(frozen=True)
class ImagingConfig:
    fwhm_arcsec: float = 2.5             # seeing guess used to smooth for detection
    detect: DetectConfig = field(default_factory=DetectConfig)
    solve: SolveConfig = field(default_factory=SolveConfig)
    link: LinkConfig = field(default_factory=LinkConfig)


@dataclass
class SequenceResult:
    solutions: list[PlateSolution | None]
    detections: pd.DataFrame             # every detection of every picture, with frame, jd_mid, ra, dec, mag
    tracklets: pd.DataFrame              # detections of moving objects, with track_id
    problems: list[str]


def process_sequence(frames: list[Frame], catalog: pd.DataFrame, cfg: ImagingConfig | None = None) -> SequenceResult:
    """Detect, solve and link. A picture that cannot be solved is skipped and reported, not guessed."""
    cfg = cfg or ImagingConfig()
    sols: list[PlateSolution | None] = []
    parts, problems = [], []
    for k, f in enumerate(frames):
        scale = float(np.sqrt(abs(np.linalg.det(f.cd))))
        src, sub = detect(f.data, cfg.fwhm_arcsec / scale, cfg.detect, f.gain, return_image=True)
        try:
            sol = solve(f, src, catalog, cfg.solve)
        except SolveError as exc:
            problems.append(f"{f.name or k}: no plate solution ({exc}); picture skipped")
            sols.append(None)
            continue
        sols.append(sol)
        src = separate_known_stars(src, sub, sol, catalog, cfg)
        ra, dec = sol.pixel_to_radec(src["x"].to_numpy(), src["y"].to_numpy())
        snr = np.clip(src["snr"].to_numpy(), 1e-3, None)
        centroid_err = cfg.fwhm_arcsec / (2.3548 * snr) * np.where(src["streak"], 2.0, 1.0)
        parts.append(src.assign(frame=k, jd_mid=f.jd_mid, band=f.band, ra=ra, dec=dec, mag=sol.mag(src["flux"]),
                                rms_mag=1.0857 / snr, sigma_arcsec=np.sqrt(sol.rms_arcsec ** 2 + centroid_err ** 2)))
    dets = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    solved = sum(s is not None for s in sols)
    if solved < cfg.link.min_detections:
        problems.append(f"only {solved} pictures solved; at least {cfg.link.min_detections} are needed to find movers")
        tracks = pd.DataFrame()
    else:
        tracks = link(dets, catalog, len(frames), cfg.link)
    return SequenceResult(sols, dets, tracks, problems)


def seeing_sigma_px(sol: PlateSolution, default: float) -> float:
    """Gaussian sigma of the stars in this picture, from matched bright stars (peak = flux / 2 pi sigma^2)."""
    m = sol.matched
    pf = m.loc[(m["snr"] > 30) & ~m["streak"] & ~m["sharp"], "peak_fraction"]
    pf = pf[pf > 0]
    return float(np.median(np.sqrt(1.0 / (2 * np.pi * pf)))) if len(pf) >= 5 else default


def separate_known_stars(src: pd.DataFrame, sub: np.ndarray, sol: PlateSolution, catalog: pd.DataFrame,
                         cfg: ImagingConfig, star_mag_tolerance: float = 0.75) -> pd.DataFrame:
    """Mark detections that are just a catalogue star, and re-measure blends.

    A detection is the star itself (`star_like`) when it sits on a catalogue star and is not much
    brighter than that star should be. A detection near a catalogue star but clearly brighter than the
    star is a blend (often an asteroid passing a star): the predicted image of every nearby catalogue
    star is subtracted and the remaining light is re-centred and re-measured (`blend_corrected`)."""
    out = src.copy()
    out["star_like"], out["blend_corrected"] = False, False
    if out.empty:
        return out
    from scipy.spatial import cKDTree

    from asteroid_tracker_agent.imaging.detect import gaussian_model, windowed_centroid

    scale = sol.scale_arcsec
    sigma = seeing_sigma_px(sol, cfg.fwhm_arcsec / scale / 2.3548)
    fwhm_px = 2.3548 * sigma
    cx, cy = sol.radec_to_pixel(catalog["ra"].to_numpy(), catalog["dec"].to_numpy())
    ny, nx = sub.shape
    inside = (cx > -10) & (cx < nx + 10) & (cy > -10) & (cy < ny + 10)
    cx, cy = cx[inside], cy[inside]
    cmag = catalog["mag"].to_numpy()[inside]
    cflux = 10 ** (-0.4 * (cmag - sol.zero_point))
    if not len(cx):
        return out
    tree = cKDTree(np.column_stack([cx, cy]))
    match_px = cfg.link.catalog_radius_arcsec / scale
    blend_px = 2.5 * fwhm_px
    det_mag = sol.mag(out["flux"].to_numpy())
    for i in np.flatnonzero(~out["sharp"].to_numpy()):
        x, y = float(out.at[i, "x"]), float(out.at[i, "y"])
        d, j = tree.query([x, y])
        if d <= match_px and not det_mag[i] < cmag[j] - star_mag_tolerance:
            out.at[i, "star_like"] = True
            continue
        near = tree.query_ball_point([x, y], blend_px)
        if not near or out.at[i, "elongation"] > 3.0:
            continue
        r = int(np.ceil(blend_px + 4 * sigma))
        x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, nx)
        y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, ny)
        stars = tree.query_ball_point([x, y], r + 4 * sigma)
        model = gaussian_model((y1 - y0, x1 - x0), cx[stars] - x0, cy[stars] - y0, cflux[stars], sigma)
        clean = sub[y0:y1, x0:x1] - model
        nx_, ny_, ok = windowed_centroid(clean, x - x0, y - y0, sigma, max_shift_px=fwhm_px)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ap = (xx - (nx_ + x0)) ** 2 + (yy - (ny_ + y0)) ** 2 <= (2.0 * fwhm_px) ** 2
        flux = float(clean[ap].sum())
        noise_flux = float(out.at[i, "flux"]) / max(float(out.at[i, "snr"]), 1e-6)   # same pixels, same noise
        if not ok or flux < 5.0 * noise_flux:
            out.at[i, "star_like"] = True     # the known stars explain the light: nothing else is there
            continue
        out.at[i, "x"], out.at[i, "y"], out.at[i, "flux"] = nx_ + x0, ny_ + y0, flux
        out.at[i, "blend_corrected"] = True
    return out


def measurement_table(tracklets: pd.DataFrame) -> pd.DataFrame:
    """Plain table for any software."""
    if tracklets.empty:
        return pd.DataFrame(columns=["track", "obs_time_utc", "ra_deg", "dec_deg", "sigma_arcsec", "mag", "band",
                                     "rate_deg_per_day", "pa_deg"])
    t = tracklets.sort_values(["track_id", "jd_mid"])
    return pd.DataFrame({
        "track": [f"L{int(i):05d}" for i in t["track_id"]],
        "obs_time_utc": [ades.jd_to_iso(j) for j in t["jd_mid"]],
        "ra_deg": t["ra"].round(7).to_numpy(), "dec_deg": t["dec"].round(7).to_numpy(),
        "sigma_arcsec": t["sigma_arcsec"].round(3).to_numpy(), "mag": t["mag"].round(2).to_numpy(),
        "band": t["band"].to_numpy(),
        "rate_deg_per_day": (t["rate_arcsec_s"] * 86400.0 / 3600.0).round(4).to_numpy(),
        "pa_deg": t["pa_deg"].round(1).to_numpy(),
    })


def ades_rows(tracklets: pd.DataFrame, stn: str = "XXX", ast_cat: str = "Gaia3", mode: str = "CCD") -> pd.DataFrame:
    """ADES rows: mid-exposure UTC times, fitted positions, per-detection uncertainties, and the
    photometric catalogue named because the magnitudes were calibrated against it."""
    if tracklets.empty:
        return pd.DataFrame(columns=ades.COLUMNS)
    t = tracklets.sort_values(["track_id", "jd_mid"])
    sig = np.maximum(t["sigma_arcsec"].to_numpy(), 0.05).round(3)
    return pd.DataFrame({
        "trkSub": [f"L{int(i):05d}" for i in t["track_id"]], "mode": mode, "stn": stn,
        "obsTime": [ades.jd_to_iso(j) for j in t["jd_mid"]],
        "ra": t["ra"].round(7).to_numpy(), "dec": t["dec"].round(7).to_numpy(),
        "rmsRA": sig, "rmsDec": sig, "astCat": ast_cat,
        "mag": t["mag"].round(2).to_numpy(), "rmsMag": t["rms_mag"].round(2).to_numpy(),
        "band": t["band"].to_numpy(), "photCat": ast_cat,
    })[ades.COLUMNS]


def write_outputs(result: SequenceResult, out_dir: str | Path, stn: str = "XXX", observer: str = "TEST ONLY",
                  ast_cat: str = "Gaia3") -> dict:
    """measurements.csv for any software, report.psv in ADES form (test only), problems.txt."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = measurement_table(result.tracklets)
    table.to_csv(out / "measurements.csv", index=False)
    rows = ades_rows(result.tracklets, stn, ast_cat)
    psv = ades.to_psv(rows, stn, observer, observer, observer,
                      comment_lines=("TEST FILE generated offline; not submitted; review before any use",))
    (out / "report.psv").write_text(psv, encoding="utf-8")
    (out / "problems.txt").write_text("\n".join(result.problems) + ("\n" if result.problems else ""), encoding="utf-8")
    return {"measurements": len(table), "tracklets": int(result.tracklets["track_id"].nunique()) if len(result.tracklets) else 0,
            "ades_problems": ades.validate_psv(psv) if len(rows) else []}
