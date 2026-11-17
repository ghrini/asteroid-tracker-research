"""A picture and what the camera knew when it was taken.

`Frame.cd` is the rough linear map from pixel offsets (x - crpix_x, y - crpix_y) to standard
coordinates (xi east, eta north) in arcsec. It comes from the FITS header (a plate solver such as ASTAP
writes it) or from the known pointing and pixel scale. The astrometric solution only uses it as a
starting guess for matching stars; the measured positions come from the fit against the catalogue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asteroid_tracker_agent.imaging.projection import radec_to_std, std_to_radec


def cd_matrix(scale_arcsec: float, rot_deg: float = 0.0, east_left: bool = True) -> np.ndarray:
    """Pixel offset -> (xi, eta) arcsec, for a pixel scale, a rotation, and the usual east-left parity."""
    t = np.radians(rot_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    parity = np.diag([-1.0 if east_left else 1.0, 1.0])
    return scale_arcsec * rot @ parity


@dataclass
class Frame:
    data: np.ndarray                         # 2-D image in counts (ADU), background not subtracted
    jd_start: float                          # exposure start, UTC Julian date
    exptime_s: float
    ra0: float                               # header guess: sky position of the reference pixel (deg)
    dec0: float
    cd: np.ndarray = field(default_factory=lambda: cd_matrix(1.0))   # header guess, arcsec per pixel
    crpix: tuple[float, float] | None = None  # reference pixel (x, y); default: image centre
    band: str = "r"
    gain: float = 1.0                        # electrons per ADU (for uncertainties)
    name: str = ""

    def __post_init__(self):
        if self.crpix is None:
            ny, nx = self.data.shape
            self.crpix = ((nx - 1) / 2.0, (ny - 1) / 2.0)

    @property
    def jd_mid(self) -> float:
        """Mid-exposure time: what the MPC wants as the observation time."""
        return self.jd_start + self.exptime_s / 2.0 / 86400.0

    def guess_pixel_to_radec(self, x, y):
        dx, dy = np.asarray(x, float) - self.crpix[0], np.asarray(y, float) - self.crpix[1]
        xi = self.cd[0, 0] * dx + self.cd[0, 1] * dy
        eta = self.cd[1, 0] * dx + self.cd[1, 1] * dy
        return std_to_radec(xi, eta, self.ra0, self.dec0)

    def guess_radec_to_pixel(self, ra, dec):
        xi, eta = radec_to_std(ra, dec, self.ra0, self.dec0)
        inv = np.linalg.inv(self.cd)
        return inv[0, 0] * xi + inv[0, 1] * eta + self.crpix[0], inv[1, 0] * xi + inv[1, 1] * eta + self.crpix[1]


# ------------------------------------------------------------------ FITS
def write_fits(frame: Frame, path: str | Path) -> None:
    """Write a frame with the standard keywords a capture program would record."""
    from astropy.io import fits
    from astropy.time import Time

    h = fits.Header()
    h["DATE-OBS"] = (Time(frame.jd_start, format="jd", scale="utc").isot, "UTC exposure start")
    h["EXPTIME"] = (frame.exptime_s, "exposure time (s)")
    h["FILTER"] = frame.band
    h["GAIN"] = frame.gain
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"] = frame.ra0, frame.dec0
    h["CRPIX1"], h["CRPIX2"] = frame.crpix[0] + 1.0, frame.crpix[1] + 1.0   # FITS pixels are 1-based
    for i in range(2):
        for j in range(2):
            h[f"CD{i + 1}_{j + 1}"] = frame.cd[i, j] / 3600.0               # degrees per pixel
    fits.PrimaryHDU(data=np.asarray(frame.data, np.float32), header=h).writeto(path, overwrite=True)


def exposure_times(h) -> tuple[float, float]:
    """(UTC start as a Julian date, exposure in seconds) from a FITS header.

    Shutter open/close times are used when the camera records them (SHUTOPEN/SHUTCLSD, as ZTF does):
    the requested start (DATE-OBS, OBSJD) can differ from the moment the shutter opened by a second or
    more, which matters for fast movers. Otherwise DATE-OBS (with TIME-OBS if the date has no time) and
    EXPTIME. Check your own camera's convention: some programs write the END or the MIDDLE of the
    exposure in DATE-OBS."""
    from astropy.time import Time

    if "SHUTOPEN" in h and "SHUTCLSD" in h:
        t0, t1 = Time(str(h["SHUTOPEN"]), scale="utc").jd, Time(str(h["SHUTCLSD"]), scale="utc").jd
        if t1 > t0:
            return t0, (t1 - t0) * 86400.0
    if "DATE-OBS" in h and "EXPTIME" in h:
        d = str(h["DATE-OBS"]).strip()
        if "T" not in d:
            if "TIME-OBS" not in h:
                raise ValueError("DATE-OBS has no time of day and there is no TIME-OBS")
            d = f"{d}T{str(h['TIME-OBS']).strip()}"
        return Time(d, scale="utc").jd, float(h["EXPTIME"])
    raise ValueError("header lacks the exposure time (DATE-OBS and EXPTIME, or SHUTOPEN and SHUTCLSD)")


def _is_plain_tan(h) -> bool:
    return (str(h.get("CTYPE1", "")).strip().endswith("-TAN") and str(h.get("CTYPE2", "")).strip().endswith("-TAN")
            and all(k in h for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"))
            and "A_ORDER" not in h and not any(k.startswith(("PV1_", "PV2_")) for k in h))


def pointing_from_wcs(h, shape) -> tuple[float, float, np.ndarray, tuple[float, float]]:
    """(ra0, dec0, cd, crpix) for any celestial WCS astropy understands (TAN, TPV, SIP, CDELT/PC, ...).

    Distortion terms are not modelled by `Frame`; instead the WCS is evaluated on a grid over the picture
    and the best linear map about the image centre is fitted. That is only the starting guess: the plate
    solution against the catalogue gives the measured positions."""
    import warnings

    from astropy.wcs import WCS, FITSFixedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        w = WCS(h, naxis=2)
    if not w.has_celestial:
        raise ValueError("no celestial WCS")
    ny, nx = shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    ra0, dec0 = (float(v) for v in w.all_pix2world(cx, cy, 0))
    gx, gy = np.meshgrid(np.linspace(0, nx - 1, 7), np.linspace(0, ny - 1, 7))
    ra, dec = w.all_pix2world(gx.ravel(), gy.ravel(), 0)
    xi, eta = radec_to_std(ra, dec, ra0, dec0)
    a = np.column_stack([gx.ravel() - cx, gy.ravel() - cy])
    cd = np.linalg.lstsq(a, np.column_stack([xi, eta]), rcond=None)[0].T
    return ra0, dec0, cd, (cx, cy)


def band_from_header(h, default: str = "r") -> str:
    """'ZTF_r' -> 'r'; otherwise the FILTER value as written."""
    name = str(h.get("FILTER", default)).strip() or default
    return name.split("_")[-1] if "_" in name else name


def read_fits(path: str | Path, band: str | None = None, hdu: int = 0) -> Frame:
    """Read a frame. Needs a celestial pointing (a plate-solved WCS) and the exposure times in the header.

    The FITS CD matrix maps pixel offsets to (xi toward east, eta toward north) in degrees, the same
    convention as `Frame.cd` (an ordinary east-left image has a negative CD1_1). Plain TAN headers are
    read directly; other projections and distortion models (TPV, SIP) go through `pointing_from_wcs`.
    Non-finite pixels (outside the detector in a cut-out, masked pixels) are set to the median."""
    from astropy.io import fits

    with fits.open(path) as hdul:
        h = hdul[hdu].header
        data = np.asarray(hdul[hdu].data, float)
    if not all(k in h for k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2")):
        raise ValueError(f"{path}: header has no sky pointing; plate-solve the image first (e.g. ASTAP)")
    bad = ~np.isfinite(data)
    if bad.any():
        data[bad] = float(np.median(data[~bad])) if (~bad).any() else 0.0
    jd_start, exptime = exposure_times(h)
    if _is_plain_tan(h):
        cd = np.array([[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]], float) * 3600.0
        ra0, dec0, crpix = float(h["CRVAL1"]), float(h["CRVAL2"]), (float(h["CRPIX1"]) - 1.0, float(h["CRPIX2"]) - 1.0)
    else:
        ra0, dec0, cd, crpix = pointing_from_wcs(h, data.shape)
    return Frame(data=data, jd_start=jd_start, exptime_s=exptime, ra0=ra0, dec0=dec0, cd=cd, crpix=crpix,
                 band=band or band_from_header(h), gain=float(h.get("GAIN", 1.0)), name=Path(path).name)
