"""Reference stars for plate solutions: Gaia DR3, moved to the date of the pictures.

Gaia DR3 positions are for epoch J2016.0. Stars move: a typical proper motion of a few to tens of
milliarcseconds per year adds up to 0.05-0.3 arcsec by 2026, and nearby stars move much more. Every star
is therefore moved to the observation date with its proper motion before it is used (linear motion,
parallax ignored; stars without a proper motion are used as they are).

The query goes to the ESA Gaia archive (public, anonymous). Results can be cached in a CSV file so a
field is only fetched once; the cache holds the J2016.0 positions and the move to the date happens on
every load.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GAIA_DR3_EPOCH_JD = 2457389.0      # J2016.0
COLUMNS = ["source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag"]


def propagate(raw: pd.DataFrame, jd: float) -> pd.DataFrame:
    """Catalogue (ra, dec, mag) at Julian date `jd` from Gaia J2016.0 positions and proper motions.

    pmra in Gaia already includes the cos(dec) factor (mas/yr along the sky)."""
    years = (float(jd) - GAIA_DR3_EPOCH_JD) / 365.25
    pmra = raw["pmra"].fillna(0.0).to_numpy(float)
    pmdec = raw["pmdec"].fillna(0.0).to_numpy(float)
    dec = raw["dec"].to_numpy(float) + pmdec * years / 3.6e6
    ra = raw["ra"].to_numpy(float) + pmra * years / 3.6e6 / np.cos(np.radians(raw["dec"].to_numpy(float)))
    return pd.DataFrame({"ra": ra % 360.0, "dec": dec, "mag": raw["phot_g_mean_mag"].to_numpy(float),
                         "source_id": raw["source_id"].to_numpy()})


def query_gaia(ra: float, dec: float, radius_deg: float, mag_limit: float = 20.5) -> pd.DataFrame:
    """Gaia DR3 stars in a circle (J2016.0 positions, proper motions, G magnitude). Needs the network."""
    from astroquery.gaia import Gaia

    adql = (f"SELECT {', '.join(COLUMNS)} FROM gaiadr3.gaia_source "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(ra)}, {float(dec)}, {float(radius_deg)})) "
            f"AND phot_g_mean_mag < {float(mag_limit)}")
    table = Gaia.launch_job_async(adql, verbose=False).get_results()
    df = table.to_pandas()
    df.columns = [c.lower() for c in df.columns]
    return df[COLUMNS]


def gaia_field(ra: float, dec: float, radius_deg: float, jd: float, mag_limit: float = 20.5,
               cache: str | Path | None = None) -> pd.DataFrame:
    """Reference catalogue (ra, dec, mag, source_id) for a field at date `jd`, cached if `cache` is given."""
    path = Path(cache) if cache else None
    if path is not None and path.exists():
        raw = pd.read_csv(path)
    else:
        raw = query_gaia(ra, dec, radius_deg, mag_limit)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            raw.to_csv(path, index=False)
    return propagate(raw, jd)
