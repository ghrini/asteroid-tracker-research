"""Synthetic moving objects injected into the real alert stream (alert level).

What this is for: measuring how well a pipeline's linking and vetting recover moving objects of
known brightness and speed (experiment E2). It is NOT a model of ZTF's detection physics and says
nothing about ZTF's true sensitivity; the detection model below is a stated assumption.

Method
- Exposure catalog: every real exposure-quadrant (pid) in the window, with time, filter, limiting
  magnitude and seeing, taken from the real alerts.
- Footprints: each (field, rcid) quadrant is approximated by a box fitted to the extent of the real
  alerts in it (the ZTF field grid is fixed, so one box serves all nights).
- Objects: moving on a great circle at constant rate and position angle, anchored at a random
  point inside a random real exposure of a two-night block and existing throughout that block
  (so a tune/test split never links across blocks). Cells: rate x magnitude x block.
- Detection: an object is detected in an exposure if it lies in that quadrant's box, with
  probability 1 / (1 + exp((m + trail_loss - diffmaglim) / 0.3)). Trailing loss uses an
  approximate Gaussian-PSF formula (ASSUMPTION): dM = 1.25 * log10(1 + 0.33 * (L / FWHM)^2),
  L = rate * 30 s. Astrometric and photometric scatter follow the S/N implied by the limit.
- Alert attributes that real pipelines use as quality scores (rb, drb, scorr, elong, nbad, nneg,
  classtar, sgscore1, distpsnr1, magnr, distnr, fwhm, magap) are resampled from real known
  asteroids of the same filter and similar magnitude, so their joint distribution is realistic.
  The trailing effect on these scores is NOT modelled.
- Synthetic rows carry no solar-system name (ssnamenr/ssdistnr are empty), ndethist = 1, and
  candid >= 9.0e18 so they never collide with real alerts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from asteroid_tracker_agent.utils.geometry import move_on_sphere

EXPOSURE_S = 30.0
SYN_CANDID_BASE = 9_000_000_000_000_000_000
DEFAULT_RATES = (0.2, 1.0, 3.0)          # deg/day: slow main belt, typical, fast near-Earth
DEFAULT_MAGS = (18.0, 19.0, 20.0, 20.5)
COPY_COLUMNS = ["rb", "drb", "scorr", "elong", "nbad", "nneg", "classtar", "sgscore1",
                "distpsnr1", "magnr", "distnr", "fwhm", "magap"]
BLOCKS = [("20260929", "20260930"), ("20261001", "20261002"), ("20261003", "20261004"),
          ("20261005", "20261006"), ("20261007", "20261008")]


# ----------------------------------------------------------------------------- geometry
def trail_loss_mag(rate_deg_day, fwhm_arcsec, exposure_s: float = EXPOSURE_S):
    """Approximate peak-flux loss (mag) from trailing; an assumption, see module docstring."""
    length = np.asarray(rate_deg_day, float) * 3600.0 / 86400.0 * exposure_s
    return 1.25 * np.log10(1.0 + 0.33 * (length / np.maximum(fwhm_arcsec, 0.5)) ** 2)


def detection_probability(mag, trail_loss, diffmaglim, scale: float = 0.3):
    x = (np.asarray(mag, float) + trail_loss - np.asarray(diffmaglim, float)) / scale
    return 1.0 / (1.0 + np.exp(np.clip(x, -50, 50)))


# ----------------------------------------------------------------------------- catalogs
def exposure_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """One row per exposure-quadrant (pid): night, field, rcid, fid, jd, diffmaglim, fwhm."""
    g = df.groupby("pid")
    cat = g.agg(night=("night", "first"), field=("field", "first"), rcid=("rcid", "first"),
                fid=("fid", "first"), jd=("jd", "median"), diffmaglim=("diffmaglim", "median"),
                fwhm=("fwhm", "median"), n_alerts=("candid", "size")).reset_index()
    return cat.dropna(subset=["jd", "diffmaglim"]).reset_index(drop=True)


def _circular_mean_ra(ra_deg):
    r = np.radians(ra_deg)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360.0)


def quadrant_boxes(df: pd.DataFrame, min_alerts: int = 200, lo: float = 0.05, hi: float = 99.95,
                   inflate: float = 1.005) -> pd.DataFrame:
    """Box per (field, rcid) in local tangent offsets around the quadrant's centre.

    Columns: field, rcid, ra_c, dec_c (deg), xi_c, eta_c (offset of the box centre from
    (ra_c, dec_c), deg on the sky), hw, hh (half width/height, deg on the sky), n.
    """
    rows = []
    for (field, rcid), q in df.groupby(["field", "rcid"]):
        if len(q) < min_alerts:
            continue
        ra_c = _circular_mean_ra(q["ra"].to_numpy())
        dec_c = float(q["dec"].median())
        dra = ((q["ra"].to_numpy() - ra_c + 180.0) % 360.0) - 180.0
        xi = dra * np.cos(np.radians(dec_c))
        eta = q["dec"].to_numpy() - dec_c
        x0, x1 = np.percentile(xi, [lo, hi])
        y0, y1 = np.percentile(eta, [lo, hi])
        rows.append({"field": field, "rcid": rcid, "ra_c": ra_c, "dec_c": dec_c,
                     "xi_c": (x0 + x1) / 2, "eta_c": (y0 + y1) / 2,
                     "hw": (x1 - x0) / 2 * inflate, "hh": (y1 - y0) / 2 * inflate, "n": len(q)})
    return pd.DataFrame(rows)


def inside_boxes(ra, dec, boxes: pd.DataFrame) -> np.ndarray:
    """Boolean array: is each (ra[i], dec[i]) inside boxes row i (aligned arrays/rows)."""
    dra = ((np.asarray(ra) - boxes["ra_c"].to_numpy() + 180.0) % 360.0) - 180.0
    xi = dra * np.cos(np.radians(boxes["dec_c"].to_numpy()))
    eta = np.asarray(dec) - boxes["dec_c"].to_numpy()
    return ((np.abs(xi - boxes["xi_c"].to_numpy()) <= boxes["hw"].to_numpy())
            & (np.abs(eta - boxes["eta_c"].to_numpy()) <= boxes["hh"].to_numpy()))


def box_random_point(box_row, rng):
    xi = box_row["xi_c"] + rng.uniform(-1, 1) * box_row["hw"]
    eta = box_row["eta_c"] + rng.uniform(-1, 1) * box_row["hh"]
    dec = box_row["dec_c"] + eta
    ra = (box_row["ra_c"] + xi / np.cos(np.radians(box_row["dec_c"]))) % 360.0
    return float(ra), float(dec)


# ----------------------------------------------------------------------------- generator
def generate_injection(df: pd.DataFrame, seed: int = 0, per_cell: int = 10,
                       rates=DEFAULT_RATES, mags=DEFAULT_MAGS, blocks=BLOCKS,
                       efficiency: float = 1.0):
    """Create synthetic movers and the alerts they would produce.

    Args:
        df: the real window table (`window.load_window()`), with `night`, truth columns, etc.
        efficiency: overall factor (0-1) multiplying every detection probability; stands in for
            alert-stream losses the physical model ignores (quality cuts, masks, chip gaps).
            Calibrate against real known asteroids; see scripts/calibrate_injection.py.
    Returns:
        (alerts, objects): `alerts` has the same columns as `df` (plus synthetic, syn_id,
        syn_mag, syn_rate, syn_pa) for synthetic rows only; `objects` has one row per synthetic
        object with its parameters and detection counts.
    """
    rng = np.random.default_rng(seed)
    exposures = exposure_catalog(df)
    boxes = quadrant_boxes(df)
    exposures = exposures.merge(boxes, on=["field", "rcid"], how="inner")
    split_of_night = df.drop_duplicates("night").set_index("night")["split"].to_dict()
    # Donor pools (real known asteroids) per filter, sorted by magnitude for fast range lookup.
    donors = {}
    for fid_, g_ in df[df["truth_known"]].groupby("fid"):
        g_ = g_.sort_values("magpsf")
        donors[int(fid_)] = (g_["magpsf"].to_numpy(), g_[COPY_COLUMNS].to_numpy())
    fallback = next(iter(donors.values()))

    alert_rows, object_rows = [], []
    syn_id = 0
    for block in blocks:
        ex_block = exposures[exposures["night"].isin(block)].reset_index(drop=True)
        if ex_block.empty:
            continue
        jd_ex = ex_block["jd"].to_numpy()
        for rate in rates:
            for mag in mags:
                for _ in range(per_cell):
                    # The object exists throughout the block; the anchor is a random exposure's
                    # random point and motion runs both forward and backward from it.
                    start = ex_block.iloc[int(rng.integers(len(ex_block)))]
                    ra0, dec0 = box_random_point(start, rng)
                    pa = float(rng.uniform(0, 360))
                    t0 = float(start["jd"])
                    dt = jd_ex - t0
                    sel = np.ones(len(dt), dtype=bool)
                    ra_t, dec_t = move_on_sphere(np.full(sel.sum(), ra0), np.full(sel.sum(), dec0),
                                                 pa, rate * dt[sel])
                    cand = ex_block[sel].copy()
                    cand["ra_true"], cand["dec_true"] = ra_t, dec_t
                    cand = cand[inside_boxes(cand["ra_true"], cand["dec_true"], cand)]
                    loss = trail_loss_mag(rate, cand["fwhm"].fillna(2.2).to_numpy())
                    p = detection_probability(mag, loss, cand["diffmaglim"].to_numpy())
                    hit = rng.random(len(cand)) < p * efficiency
                    det = cand[hit]
                    snr = 5.0 * 10 ** (0.4 * (det["diffmaglim"].to_numpy() - (mag + loss[hit])))
                    snr = np.clip(snr, 3.0, 200.0)
                    sig_m = 1.0857 / snr
                    sig_pos = np.hypot(0.15, 1.0 / snr) / 3600.0  # deg
                    n_det = len(det)
                    for k, (_, e) in enumerate(det.iterrows()):
                        mags_sorted, vals = donors.get(int(e["fid"]), fallback)
                        lo = int(np.searchsorted(mags_sorted, mag - 0.25))
                        hi = int(np.searchsorted(mags_sorted, mag + 0.25))
                        if hi <= lo:  # no donors in the window: take the 100 nearest in magnitude
                            lo, hi = max(lo - 50, 0), min(lo + 50, len(mags_sorted))
                        row = dict(zip(COPY_COLUMNS, vals[lo + int(rng.integers(hi - lo))],
                                       strict=True))
                        cosd = max(np.cos(np.radians(e["dec_true"])), 1e-3)
                        row.update({
                            "night": e["night"], "split": split_of_night[e["night"]],
                            "objectId": f"SYN{syn_id:06d}_{k}", "candid": SYN_CANDID_BASE + len(alert_rows),
                            "jd": float(e["jd"]), "fid": int(e["fid"]), "pid": int(e["pid"]),
                            "field": int(e["field"]), "rcid": int(e["rcid"]), "programid": 1,
                            "ra": float((e["ra_true"] + rng.normal(0, sig_pos[k]) / cosd) % 360.0),
                            "dec": float(e["dec_true"] + rng.normal(0, sig_pos[k])),
                            "magpsf": float(mag + loss[hit][k] + rng.normal(0, sig_m[k])),
                            "sigmapsf": float(sig_m[k]), "diffmaglim": float(e["diffmaglim"]),
                            "ssdistnr": np.nan, "ssmagnr": np.nan, "ssnamenr": None,
                            "isdiffpos": True, "ndethist": 1, "ncovhist": 1,
                            "jdstarthist": float(e["jd"]), "n_prv_candidates": 0,
                            "truth_known": False, "truth_name": None, "truth_stationary": False,
                            "synthetic": True, "syn_id": syn_id, "syn_mag": mag,
                            "syn_rate": rate, "syn_pa": pa,
                        })
                        alert_rows.append(row)
                    nights = sorted(det["night"].unique()) if n_det else []
                    per_night = det.groupby("night")["pid"].nunique() if n_det else pd.Series(dtype=int)
                    object_rows.append({
                        "syn_id": syn_id, "block": block[0], "split": split_of_night[block[0]],
                        "rate": rate, "mag": mag, "pa": pa, "ra0": ra0, "dec0": dec0, "jd0": t0,
                        "n_exposures_covered": len(cand), "n_detections": n_det,
                        "n_nights_detected": len(nights),
                        "tracklet_possible": bool((per_night >= 2).any()) if n_det else False,
                    })
                    syn_id += 1

    syn_cols = ["synthetic", "syn_id", "syn_mag", "syn_rate", "syn_pa"]
    columns = list(df.columns) + syn_cols
    alerts = pd.DataFrame(alert_rows)  # may be empty (e.g. efficiency 0): keep the full schema
    for col in columns:
        if col not in alerts.columns:
            alerts[col] = np.nan
    return alerts[columns], pd.DataFrame(object_rows)


def with_injection(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    """Real window table plus synthetic alerts, with synthetic=False on the real rows."""
    real = real.copy()
    real["synthetic"] = False
    for c in ("syn_id", "syn_mag", "syn_rate", "syn_pa"):
        real[c] = np.nan
    return pd.concat([real, synthetic], ignore_index=True)


def mix_into_night(real: pd.DataFrame, syn: pd.DataFrame) -> pd.DataFrame:
    """One night's real alerts plus that night's synthetic alerts; synthetic objects are named SYN<id>.

    Synthetic rows are marked as known objects (truth_name "SYN<id>") so scoring treats a tracklet
    made only of one synthetic object as pure and any mixture with real alerts as wrong.
    """
    both = with_injection(real, syn)
    s = both["synthetic"].astype(bool)
    both.loc[s, "truth_known"] = True
    both.loc[s, "truth_name"] = "SYN" + both.loc[s, "syn_id"].astype(int).astype(str)
    both["truth_known"] = both["truth_known"].astype(bool)
    return both
