"""A simulated sky for simulated telescopes: what a camera would record, given where the mount really points.

`SkyScene` holds catalogue stars and moving objects with known motion, and a `CameraModel`. `render()` draws
one exposure: the pointing is sampled through the exposure (so stars trail if the mount does not track them,
and movers trail by their motion relative to the mount), then sky, photon and read noise, fixed hot pixels and
random cosmic rays are added. `truth()` says where every mover really was, for scoring.

Used by `SimulatedTelescope` (virtual clock) and, as an image source, by `AlpacaTelescope` on the ASCOM
simulators, whose own camera only returns a fixed test pattern. Pictures made here are labelled as simulated
in their FITS header. Nothing here is used with real hardware.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from asteroid_tracker_agent.imaging.frames import cd_matrix
from asteroid_tracker_agent.imaging.projection import radec_to_std
from asteroid_tracker_agent.imaging.synth import Mover, SynthConfig, make_catalog, psf_stamp
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, sky_offsets_arcsec


@dataclass(frozen=True)
class CameraModel:
    shape: tuple[int, int] = (600, 800)      # (ny, nx) pixels
    scale_arcsec: float = 1.5                # arcsec per pixel
    rot_deg: float = 0.0                     # camera rotation on the sky
    fwhm_arcsec: float = 2.5
    zero_point: float = 23.0                 # magnitude giving 1 count per second
    sky_counts_per_s: float = 5.0            # per pixel
    read_noise: float = 8.0
    psf_wing_fraction: float = 0.1           # real optics put some light in a wider halo
    hot_pixels: int = 5
    cosmic_rays_per_frame: int = 4
    trail_steps: int = 15

    @property
    def cd(self) -> np.ndarray:
        """Pixel offset -> (xi east, eta north) arcsec, east to the left as usual."""
        return cd_matrix(self.scale_arcsec, self.rot_deg)

    @property
    def half_diagonal_deg(self) -> float:
        ny, nx = self.shape
        return float(np.hypot(nx, ny)) * self.scale_arcsec / 3600.0 / 2.0


@dataclass
class SkyScene:
    catalog: pd.DataFrame                    # true star positions and magnitudes (also the reference catalogue)
    movers: tuple[Mover, ...] = ()
    camera: CameraModel = field(default_factory=CameraModel)
    seed: int = 0

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)
        ny, nx = self.camera.shape
        self.hot = [(int(self._rng.integers(4, nx - 4)), int(self._rng.integers(4, ny - 4)))
                    for _ in range(self.camera.hot_pixels)]

    @classmethod
    def around(cls, ra: float, dec: float, movers: tuple[Mover, ...] = (), camera: CameraModel | None = None,
               star_density_per_deg2: float = 2500.0, radius_factor: float = 3.0, seed: int = 0) -> SkyScene:
        """A random star field around (ra, dec), big enough for pointing errors and drift."""
        camera = camera or CameraModel()
        side = int(2 * radius_factor * camera.half_diagonal_deg * 3600.0 / 1.2 / 1.25)   # make_catalog's margin
        cfg = SynthConfig(shape=(side, side), scale_arcsec=1.2, star_density_per_deg2=star_density_per_deg2, seed=seed)
        return cls(make_catalog(ra, dec, cfg, np.random.default_rng(seed)), tuple(movers), camera, seed)

    # ------------------------------------------------------------------ truth
    def truth(self, jd_mid: float) -> pd.DataFrame:
        rows = [{"name": m.name, "ra": float(p[0]), "dec": float(p[1]), "mag": m.mag}
                for m in self.movers for p in [m.position(jd_mid)]]
        return pd.DataFrame(rows, columns=["name", "ra", "dec", "mag"])

    def residuals(self, tracklets: pd.DataFrame, max_arcsec: float = 5.0) -> pd.DataFrame:
        """Each measured detection against the nearest planted mover at the detection's own (reported) time:
        along-track and cross-track error in arcsec. A timing error moves a measurement along the track only;
        `implied_dt_s` is the along-track error divided by the speed (positive: the reported time is earlier
        than the real one). Detections with no mover within
        `max_arcsec` get name "unexplained"."""
        cols = ["track_id", "name", "jd_mid", "speed_arcsec_s", "along_arcsec", "cross_arcsec", "error_arcsec",
                "implied_dt_s"]
        rows = []
        for _, r in tracklets.iterrows():
            truth = self.truth(float(r["jd_mid"]))
            if truth.empty:
                continue
            d = np.atleast_1d(angular_sep_arcsec(truth["ra"].to_numpy(), truth["dec"].to_numpy(), r["ra"], r["dec"]))
            i = int(np.argmin(d))
            if d[i] > max_arcsec:
                rows.append({"track_id": r["track_id"], "name": "unexplained", "jd_mid": r["jd_mid"],
                             "error_arcsec": float(d[i])})
                continue
            m = next(mv for mv in self.movers if mv.name == truth["name"].iloc[i])
            e, n = sky_offsets_arcsec(r["ra"], r["dec"], truth["ra"].iloc[i], truth["dec"].iloc[i])
            speed = float(np.hypot(m.rate_east, m.rate_north))
            ue, un = (m.rate_east / speed, m.rate_north / speed) if speed > 0 else (1.0, 0.0)
            along, cross = float(e * ue + n * un), float(-e * un + n * ue)
            rows.append({"track_id": r["track_id"], "name": m.name, "jd_mid": r["jd_mid"], "speed_arcsec_s": speed,
                         "along_arcsec": along,
                         "cross_arcsec": cross, "error_arcsec": float(np.hypot(along, cross)),
                         "implied_dt_s": along / speed if speed > 0 else float("nan")})
        return pd.DataFrame(rows, columns=cols)

    # ------------------------------------------------------------------ rendering
    def render(self, jd_start: float, exptime_s: float, pointing_at: Callable[[float], tuple[float, float]],
               cloudy: bool = False) -> np.ndarray:
        """One exposure. `pointing_at(jd)` is where the image centre really points (ICRS degrees).
        `cloudy` keeps only sky, noise and junk (nothing to plate-solve on)."""
        cam = self.camera
        ny, nx = cam.shape
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        inv = np.linalg.inv(cam.cd)
        sigma_px = cam.fwhm_arcsec / cam.scale_arcsec / 2.3548
        wing = {"wing_fraction": cam.psf_wing_fraction}
        times = jd_start + np.linspace(0.0, exptime_s, cam.trail_steps) / 86400.0
        points = [pointing_at(float(t)) for t in times]
        img = np.full(cam.shape, cam.sky_counts_per_s * exptime_s, float)

        def to_pix(ra, dec, p):
            xi, eta = radec_to_std(ra, dec, p[0], p[1])
            return inv[0, 0] * xi + inv[0, 1] * eta + cx, inv[1, 0] * xi + inv[1, 1] * eta + cy

        if not cloudy:
            ra_c, dec_c = points[len(points) // 2]
            near = _within(self.catalog, ra_c, dec_c, cam.half_diagonal_deg * 1.2 + 0.05)
            flux = exptime_s * 10 ** (-0.4 * (near["mag"].to_numpy() - cam.zero_point))
            first = np.array(points[0])
            still = all(np.allclose(np.array(p), first, atol=0.01 / 3600.0) for p in points)
            steps = [points[0]] if still else points
            for p in steps:                                   # trailed when the mount moves against the stars
                xs, ys = to_pix(near["ra"].to_numpy(), near["dec"].to_numpy(), p)
                for x, y, f in zip(xs, ys, flux, strict=True):
                    if -15 < x < nx + 15 and -15 < y < ny + 15:
                        psf_stamp(img, x, y, f / len(steps), sigma_px, **wing)
            for m in self.movers:
                f = exptime_s * 10 ** (-0.4 * (m.mag - cam.zero_point)) / len(times)
                for t, p in zip(times, points, strict=True):
                    x, y = to_pix(*m.position(float(t)), p)
                    if -15 < x < nx + 15 and -15 < y < ny + 15:
                        psf_stamp(img, float(x), float(y), f, sigma_px, **wing)
        noisy = self._rng.poisson(np.clip(img, 0, None)).astype(float) + self._rng.normal(0, cam.read_noise, cam.shape)
        for hx, hy in self.hot:
            noisy[hy, hx] += 20000.0
        for _ in range(cam.cosmic_rays_per_frame):
            x, y = int(self._rng.integers(2, nx - 2)), int(self._rng.integers(2, ny - 2))
            noisy[y, x] += self._rng.uniform(2000, 20000)
        return noisy


@dataclass
class SkyAtlas:
    """Several separate star fields (each a `SkyScene` with its own planted movers) behaving as one sky: a
    picture is drawn from the field nearest the pointing. Mover names must be unique across fields."""
    scenes: list[SkyScene]

    @property
    def camera(self) -> CameraModel:
        return self.scenes[0].camera

    @property
    def movers(self) -> tuple[Mover, ...]:
        return tuple(m for s in self.scenes for m in s.movers)

    def nearest(self, ra: float, dec: float) -> SkyScene:
        def dist(s: SkyScene) -> float:
            c = s.catalog
            xi, eta = radec_to_std(float(c["ra"].median()), float(c["dec"].median()), ra, dec)
            return float(np.hypot(xi, eta))
        return min(self.scenes, key=dist)

    def catalog_for(self, ra: float, dec: float, jd: float | None = None) -> pd.DataFrame:
        return self.nearest(ra, dec).catalog

    def render(self, jd_start: float, exptime_s: float, pointing_at, cloudy: bool = False) -> np.ndarray:
        mid = pointing_at(jd_start + exptime_s / 2.0 / 86400.0)
        return self.nearest(*mid).render(jd_start, exptime_s, pointing_at, cloudy)

    def truth(self, jd_mid: float) -> pd.DataFrame:
        parts = [s.truth(jd_mid) for s in self.scenes]
        return pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) \
            else parts[0]

    def residuals(self, tracklets: pd.DataFrame, max_arcsec: float = 5.0) -> pd.DataFrame:
        return SkyScene(pd.DataFrame(columns=["ra", "dec", "mag"]), self.movers, self.camera).residuals(tracklets, max_arcsec)


def timing_offset_s(residuals: pd.DataFrame) -> float:
    """Best single clock offset explaining the along-track errors (speed-weighted least squares): positive
    when the reported times are earlier than the real ones. Slow movers say little about timing, so they
    get little weight."""
    r = residuals.dropna(subset=["along_arcsec", "speed_arcsec_s"])
    v2 = float((r["speed_arcsec_s"] ** 2).sum())
    return float((r["along_arcsec"] * r["speed_arcsec_s"]).sum() / v2) if v2 > 0 else float("nan")


def _within(cat: pd.DataFrame, ra: float, dec: float, radius_deg: float) -> pd.DataFrame:
    xi, eta = radec_to_std(cat["ra"].to_numpy(), cat["dec"].to_numpy(), ra, dec)
    return cat[np.hypot(xi, eta) <= radius_deg * 3600.0]


def fits_header(jd_start: float, exptime_s: float, filter_name: str, ra: float, dec: float, camera: CameraModel,
                site=None, simulated: bool = True):
    """FITS header for a picture: time, filter, the mount's (believed) pointing as a rough TAN WCS."""
    from astropy.io import fits
    from astropy.time import Time

    h = fits.Header()
    h["DATE-OBS"] = (Time(jd_start, format="jd", scale="utc").isot, "UTC exposure start")
    h["EXPTIME"] = (float(exptime_s), "exposure length (s)")
    h["FILTER"] = filter_name
    h["IMAGETYP"] = "Light"
    if site is not None:
        h["SITELAT"], h["SITELONG"], h["SITEELEV"] = site.lat_deg, site.lon_deg, site.alt_m
    ny, nx = camera.shape
    cd = camera.cd / 3600.0
    h["RA"], h["DEC"] = (ra, "mount pointing, ICRS deg"), (dec, "mount pointing, ICRS deg")
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"] = ra, dec
    h["CRPIX1"], h["CRPIX2"] = (nx + 1) / 2.0, (ny + 1) / 2.0
    for i in range(2):
        for j in range(2):
            h[f"CD{i + 1}_{j + 1}"] = cd[i, j]
    h["COMMENT"] = "WCS is the mount's pointing only (not plate-solved)"
    if simulated:
        h["SIMSKY"] = (True, "picture drawn by a sky simulator, not a camera")
    return h
