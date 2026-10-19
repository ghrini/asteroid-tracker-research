"""Ground-truth checks for known solar-system objects in ZTF alerts.

ZTF alerts carry `ssnamenr`, `ssdistnr`, `ssmagnr` (nearest MPC object, distance in arcsec,
predicted mag). That is a *weak* label produced by ZTF itself. Before using it as an answer key
we verify it independently: ask JPL Horizons where that object really was at the alert's time,
as seen from ZTF (MPC code I41), and compare with the alert's own position.

Horizons quantity 1 is the *astrometric* RA/Dec, which is what a detection position is
comparable to (apparent coordinates would be offset by precession/nutation/aberration; a similar
frame mix-up caused a ~1100-2400 arcsec error in another project's logs).
"""
from __future__ import annotations

import math
import re
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

ZTF_MPC_CODE = "I41"  # Palomar Mountain--ZTF


def angular_sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    """Great-circle separation in arcsec (inputs in degrees)."""
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = (math.sin((d2 - d1) / 2) ** 2
         + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2)
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h)))) * 3600.0


def normalize_designation(name: str) -> str:
    """Packed provisional designations ("2017DB37") need a space for Horizons ("2017 DB37").

    Numbered objects ("13279") and already-spaced names pass through unchanged.
    """
    name = str(name).strip()
    m = re.fullmatch(r"(\d{4})([A-Z]{2}\d*)", name)
    return f"{m.group(1)} {m.group(2)}" if m else name


def horizons_position(designation: str, jd: float, location: str = ZTF_MPC_CODE):
    """(ra_deg, dec_deg, V_mag) of a small body at Julian date `jd` as seen from `location`."""
    from astroquery.jplhorizons import Horizons

    obj = Horizons(id=normalize_designation(designation), id_type="smallbody", location=location, epochs=float(jd))
    eph = obj.ephemerides(quantities="1,9")
    return float(eph["RA"][0]), float(eph["DEC"][0]), float(eph["V"][0])


def is_numbered(name) -> bool:
    """True for numbered minor planets ("13279"); False for provisional designations."""
    return isinstance(name, str) and re.fullmatch(r"\d+", name.strip()) is not None


def select_known_object_alerts(df: pd.DataFrame, n: int, seed: int = 0,
                               max_ssdistnr: float = 5.0,
                               numbered_only: bool = True) -> pd.DataFrame:
    """Random sample of n alerts near a known object, one alert per object.

    Keeps positive-subtraction detections with a named nearby object within max_ssdistnr arcsec.
    ZTF's ssdistnr is rounded to whole arcsec (0 means under 0.5, 1 means 0.5-1.5).

    numbered_only (default): keep only numbered asteroids. Their orbits are well determined and
    the labels verified against JPL to <0.6 arcsec on 2026-10-17. Provisional designations
    (short arcs) are not reliably verifiable: some labelled ones were 7-94,000 arcsec from the
    JPL position despite ssdistnr <= 1.
    """
    ok = df[df["ssnamenr"].notna() & df["isdiffpos"].fillna(False)
            & (df["ssdistnr"].fillna(1e9) <= max_ssdistnr)]
    if numbered_only:
        ok = ok[ok["ssnamenr"].map(is_numbered)]
    ok = ok.drop_duplicates(subset="ssnamenr")
    if len(ok) <= n:
        return ok.reset_index(drop=True)
    return ok.sample(n=n, random_state=seed).reset_index(drop=True)


def spot_check(sample: pd.DataFrame,
               position_fn: Callable[[str, float], tuple[float, float, float]] = horizons_position,
               pause_s: float = 0.25) -> pd.DataFrame:
    """Compare each alert position with an independent ephemeris position.

    Returns one row per alert with the separation in arcsec (NaN plus an error message if the
    ephemeris lookup failed).
    """
    rows = []
    for rec in sample.to_dict("records"):
        out = {"objectId": rec["objectId"], "candid": rec["candid"], "ssnamenr": rec["ssnamenr"],
               "jd": rec["jd"], "fid": rec["fid"], "ssdistnr_ztf": rec["ssdistnr"],
               "magpsf": rec["magpsf"], "ssmagnr_ztf": rec["ssmagnr"],
               "ra_alert": rec["ra"], "dec_alert": rec["dec"],
               "ra_jpl": np.nan, "dec_jpl": np.nan, "v_jpl": np.nan,
               "sep_arcsec": np.nan, "error": None}
        try:
            ra, dec, v = position_fn(rec["ssnamenr"], rec["jd"])
            out.update(ra_jpl=ra, dec_jpl=dec, v_jpl=v,
                       sep_arcsec=angular_sep_arcsec(rec["ra"], rec["dec"], ra, dec))
        except Exception as exc:  # one bad lookup must not stop the batch
            out["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        rows.append(out)
        if pause_s:
            time.sleep(pause_s)
    return pd.DataFrame(rows)


def summarize_spot_check(result: pd.DataFrame) -> dict:
    ok = result["sep_arcsec"].dropna()
    n = len(result)
    summary = {"n_checked": n, "n_ok": len(ok), "n_failed": int(n - len(ok))}
    if len(ok):
        summary.update(
            median_sep_arcsec=float(ok.median()),
            p90_sep_arcsec=float(ok.quantile(0.9)),
            max_sep_arcsec=float(ok.max()),
            frac_within_2=float((ok <= 2).mean()),
            frac_within_5=float((ok <= 5).mean()),
            frac_within_10=float((ok <= 10).mean()),
        )
    return summary
