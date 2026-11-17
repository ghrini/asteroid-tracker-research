"""Synthetic picture sequences with known answers.

A field of stars from a made-up catalogue, observed several times by a mount tracking the stars, with
Gaussian seeing, sky background, photon and read noise, a few hot pixels (same pixel in every picture),
cosmic-ray hits (random, sharp, one picture each), small pointing dithers between pictures, and a
header pointing that is deliberately a little wrong (offset and rotation), as a real header is.
Movers are drawn as streaks along their motion during each exposure.

What is NOT modelled: optical distortion, flat-field errors, saturation and blooming, crowding beyond
chance overlaps, clouds, variable seeing, colour terms, differential refraction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from asteroid_tracker_agent.imaging.frames import Frame, cd_matrix
from asteroid_tracker_agent.imaging.projection import radec_to_std, std_to_radec
from asteroid_tracker_agent.utils.geometry import offset_to_sky


@dataclass(frozen=True)
class Mover:
    """A moving object: position at `jd0` (deg) and on-sky rate (arcsec/s, east and north)."""
    name: str
    ra: float
    dec: float
    jd0: float
    rate_east: float
    rate_north: float
    mag: float

    def position(self, jd):
        dt = (np.asarray(jd, float) - self.jd0) * 86400.0
        return offset_to_sky(self.ra, self.dec, self.rate_east * dt, self.rate_north * dt)


@dataclass(frozen=True)
class SynthConfig:
    shape: tuple[int, int] = (700, 700)      # pixels (ny, nx)
    scale_arcsec: float = 1.2                # arcsec per pixel
    rot_deg: float = 0.0                     # true rotation of the camera
    fwhm_arcsec: float = 2.6                 # seeing
    zero_point: float = 23.0                 # magnitude giving 1 count/s
    sky_counts_per_s: float = 5.0            # per pixel
    read_noise: float = 8.0                  # electrons (gain 1)
    star_density_per_deg2: float = 2500.0
    star_mag_range: tuple[float, float] = (12.0, 20.5)
    hot_pixels: int = 6
    cosmic_rays_per_frame: int = 4
    dither_arcsec: float = 3.0               # random pointing change between pictures
    header_offset_arcsec: float = 25.0       # error of the header pointing
    header_rot_error_deg: float = 0.3        # error of the header rotation
    trail_steps: int = 21                    # sub-steps used to draw a moving object's streak
    psf_wing_fraction: float = 0.0           # share of each star's light in a wider halo (real optics); 0 = pure Gaussian
    psf_wing_scale: float = 2.5              # halo width relative to the core
    seed: int = 0


@dataclass
class SynthSequence:
    frames: list[Frame]
    catalog: pd.DataFrame                     # reference stars: ra, dec, mag (what Gaia would give)
    truth: pd.DataFrame                       # movers at mid-exposure: frame, name, ra, dec, mag, x, y
    hot_pixels: list[tuple[int, int]] = field(default_factory=list)


def _psf_stamp(img, x, y, flux, sigma_px, wing_fraction: float = 0.0, wing_scale: float = 2.5):
    """Add a star of total `flux` centred at (x, y): a Gaussian core, plus an optional wider halo."""
    if wing_fraction > 0:
        _psf_stamp(img, x, y, flux * (1 - wing_fraction), sigma_px)
        _psf_stamp(img, x, y, flux * wing_fraction, sigma_px * wing_scale)
        return
    r = int(np.ceil(4 * sigma_px))
    x0, y0 = round(float(x)), round(float(y))
    ny, nx = img.shape
    xs = np.arange(max(x0 - r, 0), min(x0 + r + 1, nx))
    ys = np.arange(max(y0 - r, 0), min(y0 + r + 1, ny))
    if len(xs) == 0 or len(ys) == 0:
        return
    gx = np.exp(-0.5 * ((xs - x) / sigma_px) ** 2)
    gy = np.exp(-0.5 * ((ys - y) / sigma_px) ** 2)
    img[np.ix_(ys, xs)] += flux * np.outer(gy, gx) / (2 * np.pi * sigma_px ** 2)


def make_catalog(ra0: float, dec0: float, cfg: SynthConfig, rng) -> pd.DataFrame:
    """Stars over the field plus a margin, with a power-law (more faint than bright) magnitude spread."""
    half_deg = 0.5 * max(cfg.shape) * cfg.scale_arcsec / 3600.0 * 1.25
    area = (2 * half_deg) ** 2
    n = rng.poisson(cfg.star_density_per_deg2 * area)
    xi = rng.uniform(-half_deg, half_deg, n) * 3600.0
    eta = rng.uniform(-half_deg, half_deg, n) * 3600.0
    lo, hi = cfg.star_mag_range
    u = rng.uniform(0, 1, n)
    mag = hi + np.log10(u + 10 ** ((lo - hi) * 0.6)) / 0.6     # number counts rising ~ 10^(0.6 m)
    mag = np.clip(mag, lo, hi)
    ra, dec = std_to_radec(xi, eta, ra0, dec0)
    return pd.DataFrame({"ra": ra, "dec": dec, "mag": mag})


def make_sequence(ra0: float, dec0: float, jd0: float, n_frames: int = 5, cadence_s: float = 120.0,
                  exptime_s: float = 60.0, movers: tuple[Mover, ...] = (), cfg: SynthConfig | None = None,
                  band: str = "r", extra_stars: pd.DataFrame | None = None) -> SynthSequence:
    """`n_frames` pictures, one every `cadence_s` seconds starting at `jd0`, centred near (ra0, dec0).
    `extra_stars` (ra, dec, mag) are added to the sky and to the catalogue (for set-up test cases)."""
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    catalog = make_catalog(ra0, dec0, cfg, rng)
    if extra_stars is not None and len(extra_stars):
        catalog = pd.concat([catalog, extra_stars[["ra", "dec", "mag"]]], ignore_index=True)
    ny, nx = cfg.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    sigma_px = cfg.fwhm_arcsec / cfg.scale_arcsec / 2.3548
    m_true = cd_matrix(cfg.scale_arcsec, cfg.rot_deg)
    m_inv = np.linalg.inv(m_true)
    hot = [(int(rng.integers(5, nx - 5)), int(rng.integers(5, ny - 5))) for _ in range(cfg.hot_pixels)]
    # the header guess is wrong by the same amount in every picture (a systematic error)
    off_dir = rng.uniform(0, 2 * np.pi)
    head_ra, head_dec = offset_to_sky(ra0, dec0, cfg.header_offset_arcsec * np.sin(off_dir),
                                      cfg.header_offset_arcsec * np.cos(off_dir))
    head_cd = cd_matrix(cfg.scale_arcsec, cfg.rot_deg + cfg.header_rot_error_deg)

    frames, truth = [], []
    for k in range(n_frames):
        jd_start = jd0 + k * cadence_s / 86400.0
        # true pointing of this picture (small dither); the header does not know the dither
        d = rng.normal(0, cfg.dither_arcsec, 2) if k else np.zeros(2)
        tra, tdec = offset_to_sky(ra0, dec0, d[0], d[1])
        img = np.full(cfg.shape, cfg.sky_counts_per_s * exptime_s, float)

        def to_pix(ra, dec, tra=tra, tdec=tdec):
            xi, eta = radec_to_std(ra, dec, tra, tdec)
            return m_inv[0, 0] * xi + m_inv[0, 1] * eta + cx, m_inv[1, 0] * xi + m_inv[1, 1] * eta + cy

        xs, ys = to_pix(catalog["ra"].to_numpy(), catalog["dec"].to_numpy())
        fluxes = exptime_s * 10 ** (-0.4 * (catalog["mag"].to_numpy() - cfg.zero_point))
        wing = {"wing_fraction": cfg.psf_wing_fraction, "wing_scale": cfg.psf_wing_scale}
        for x, y, f in zip(xs, ys, fluxes, strict=True):
            if -10 < x < nx + 10 and -10 < y < ny + 10:
                _psf_stamp(img, x, y, f, sigma_px, **wing)
        jd_mid = jd_start + exptime_s / 2 / 86400.0
        for m in movers:
            f = exptime_s * 10 ** (-0.4 * (m.mag - cfg.zero_point))
            for t in jd_start + np.linspace(0, exptime_s, cfg.trail_steps) / 86400.0:
                x, y = to_pix(*m.position(t))
                _psf_stamp(img, float(x), float(y), f / cfg.trail_steps, sigma_px, **wing)
            ra_m, dec_m = m.position(jd_mid)
            xm, ym = to_pix(ra_m, dec_m)
            truth.append({"frame": k, "name": m.name, "jd_mid": jd_mid, "ra": float(ra_m), "dec": float(dec_m),
                          "mag": m.mag, "x": float(xm), "y": float(ym)})
        noisy = rng.poisson(np.clip(img, 0, None)).astype(float) + rng.normal(0, cfg.read_noise, cfg.shape)
        for hx, hy in hot:
            noisy[hy, hx] += 20000.0
        for _ in range(cfg.cosmic_rays_per_frame):
            x, y = int(rng.integers(2, nx - 2)), int(rng.integers(2, ny - 2))
            noisy[y, x] += rng.uniform(2000, 20000)
            if rng.uniform() < 0.5:                       # some hits light up two pixels
                noisy[y, x + 1] += rng.uniform(1000, 8000)
        frames.append(Frame(data=noisy, jd_start=jd_start, exptime_s=exptime_s, ra0=float(head_ra),
                            dec0=float(head_dec), cd=head_cd, crpix=(cx, cy), band=band, name=f"synth_{k:02d}"))
    return SynthSequence(frames, catalog, pd.DataFrame(truth), hot)
