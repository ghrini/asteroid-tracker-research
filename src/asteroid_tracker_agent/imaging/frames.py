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


def read_fits(path: str | Path, band: str | None = None) -> Frame:
    """Read a frame. Needs DATE-OBS, EXPTIME and a TAN pointing (CRVAL/CRPIX/CD) in the header.

    The FITS CD matrix maps pixel offsets to (xi toward east, eta toward north) in degrees, the same
    convention as `Frame.cd` (an ordinary east-left image has a negative CD1_1)."""
    from astropy.io import fits
    from astropy.time import Time

    with fits.open(path) as hdul:
        h = hdul[0].header
        data = np.asarray(hdul[0].data, float)
    missing = [k for k in ("DATE-OBS", "EXPTIME", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2") if k not in h]
    if missing:
        raise ValueError(f"{path}: header lacks {missing}; plate-solve the image first (e.g. ASTAP)")
    if all(k in h for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")):
        cd = np.array([[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]], float) * 3600.0
    elif "CDELT1" in h:
        cd = np.diag([h["CDELT1"], h["CDELT2"]]).astype(float) * 3600.0
    else:
        raise ValueError(f"{path}: no CD matrix or CDELT in the header")
    return Frame(data=data, jd_start=Time(h["DATE-OBS"], scale="utc").jd, exptime_s=float(h["EXPTIME"]),
                 ra0=float(h["CRVAL1"]), dec0=float(h["CRVAL2"]), cd=cd,
                 crpix=(float(h["CRPIX1"]) - 1.0, float(h["CRPIX2"]) - 1.0),
                 band=band or str(h.get("FILTER", "r")), gain=float(h.get("GAIN", 1.0)),
                 name=Path(path).name)
