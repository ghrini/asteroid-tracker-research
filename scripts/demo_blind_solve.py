#!/usr/bin/env python3
"""
Blind plate solving with ASTAP, on a C8-sized picture whose mount pointing is 10 arcmin off.

A picture of a real star field (Gaia DR3 positions, fetched once from the public ESA Gaia archive and cached in
data/real_imaging/astap_c8/) is drawn as a Celestron C8 with the 0.63x reducer and a mid-size camera binned 2x2
would see it (1.2"/px, 0.37 deg), with the mount's believed pointing 10 arcmin away in the header (a GoTo mount
such as the Advanced VX can be that far off). Then:
  1. the project's own plate solver alone (needs the pointing within about 2 arcmin): fails;
  2. ASTAP finds the pointing blind, and the project's solver fits the picture from there: the measured
     pointing error is compared with the truth.

Needs ASTAP (astap_cli.exe and the D50 star database; see docs/MY_TELESCOPE.md).

Usage:
    python scripts/demo_blind_solve.py
    python scripts/demo_blind_solve.py --offset-arcmin 30
"""
import argparse
import sys
import time
from pathlib import Path

from asteroid_tracker_agent.imaging import blind
from asteroid_tracker_agent.imaging.catalog import gaia_field
from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene, fits_header
from asteroid_tracker_agent.imaging.solver import solve_file
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, offset_to_sky

FIELD = (40.0, 20.0)                       # an ordinary field near the ecliptic (RA, Dec in deg)
JD = 2461330.80                            # 2026-10-17
CACHE = Path("data/real_imaging/astap_c8/gaia_dr3.csv")
C8_CAMERA = CameraModel(shape=(1100, 1100), scale_arcsec=1.2, fwhm_arcsec=3.0, zero_point=24.5,
                        sky_counts_per_s=20.0, read_noise=4.0)


def make_picture(path: Path, offset_arcmin: float, exptime_s: float = 30.0, cache: Path = CACHE):
    """Draw the field at FIELD and write it with the header pointing `offset_arcmin` away (east and north).
    Returns (true centre, header pointing, catalogue)."""
    from astropy.io import fits

    radius = 0.30 + offset_arcmin / 60.0 * 1.5
    catalog = gaia_field(*FIELD, radius, JD, mag_limit=18.5, cache=cache)
    scene = SkyScene(catalog, (), C8_CAMERA, seed=1)
    true_centre = FIELD
    head = tuple(float(v) for v in offset_to_sky(*FIELD, offset_arcmin * 60 / 2**0.5, offset_arcmin * 60 / 2**0.5))
    data = scene.render(JD, exptime_s, lambda jd: true_centre)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=data.astype("float32"), header=fits_header(JD, exptime_s, "r", *head, C8_CAMERA)).writeto(
        path, overwrite=True)
    return true_centre, head, catalog


def main() -> int:
    ap = argparse.ArgumentParser(description="ASTAP blind plate solving on a C8-sized picture")
    ap.add_argument("--offset-arcmin", type=float, default=10.0)
    ap.add_argument("--out", default="runs/blind_solve/picture.fits")
    args = ap.parse_args()
    if blind.find_astap() is None or blind.find_database() is None:
        print("ASTAP is not installed: astap_cli.exe and a star database (see docs/MY_TELESCOPE.md)")
        return 1
    path = Path(args.out)
    t = time.perf_counter()
    truth, head, catalog = make_picture(path, args.offset_arcmin)
    print(f"picture: {path} ({C8_CAMERA.shape[1]}x{C8_CAMERA.shape[0]} px at {C8_CAMERA.scale_arcsec}\"/px, "
          f"{len(catalog)} Gaia stars nearby; drawn in {time.perf_counter() - t:.1f} s); header pointing "
          f"{angular_sep_arcsec(*truth, *head) / 60:.1f} arcmin from the truth")

    first = solve_file(path, catalog, write_wcs=False)
    print(f"1. own solver from the header pointing: {'solved' if first.solved else 'FAILED'} ({first.message})")

    b = blind.astap_solve(path, *head, radius_deg=5.0, fov_deg=C8_CAMERA.shape[0] * C8_CAMERA.scale_arcsec / 3600)
    if not b.solved:
        print(f"2. ASTAP: FAILED ({b.message})")
        return 1
    print(f"2. ASTAP: centre {angular_sep_arcsec(b.ra_deg, b.dec_deg, *truth):.1f} arcsec from the truth "
          f"({b.message})")
    fine = solve_file(path, catalog, write_wcs=False, start=b)
    if not fine.solved:
        print(f"3. own solver from ASTAP's answer: FAILED ({fine.message})")
        return 1
    print(f"3. own solver from ASTAP's answer: centre {angular_sep_arcsec(fine.ra_deg, fine.dec_deg, *truth):.2f} "
          f"arcsec from the truth; mount pointing error measured {fine.pointing_error_arcsec:.1f} arcsec "
          f"(true {angular_sep_arcsec(*truth, *head):.1f}); {fine.message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
