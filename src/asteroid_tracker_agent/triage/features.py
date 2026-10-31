"""Tracklet features for triage: everything a real pipeline knows when it must decide.

Blind: built from candidate alerts and the linker's output only (asserted). Used by the non-LLM
baselines (rule, logistic regression, gradient boosting) and to write the case files shown to the
LLM, so all methods see the same information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from asteroid_tracker_agent.pipeline import tracklets
from asteroid_tracker_agent.pipeline.blind import assert_blind
from asteroid_tracker_agent.utils.geometry import sky_offsets_arcsec

DET_COLUMNS = ["candid", "jd", "ra", "dec", "pid", "fid", "magpsf", "sigmapsf", "drb", "rb", "elong", "fwhm",
               "scorr", "nbad", "nneg", "distpsnr1", "sgscore1", "diffmaglim", "ndethist"]

FEATURE_COLUMNS = [
    "n_det", "kind_code", "span_min", "rate_deg_day", "pair_score", "resid_mid_arcsec", "max_gap_min",
    "drb_min", "drb_mean", "rb_min", "rb_mean", "elong_max", "fwhm_max", "fwhm_ratio", "scorr_min",
    "nbad_max", "nneg_max", "dmag", "mag_mean", "n_filters", "distpsnr1_min", "sgscore1_max",
    "mag_minus_lim", "ndethist_max", "deg_min", "deg_max", "deg_mean", "density_per_deg2",
]
KIND_CODE = {"pair": 2, "triple": 3, "chain": 4}
DENSITY_RADIUS_DEG = 0.5


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def tracklet_table(cands: pd.DataFrame, members: pd.DataFrame, link_params: dict | None = None) -> pd.DataFrame:
    """One row per tracklet with FEATURE_COLUMNS (plus tracklet_id, n_det).

    `link_params` must be the parameters the linker used (they define the candidate edges whose
    degree measures ambiguity).
    """
    assert_blind(cands)
    if members.empty:
        return pd.DataFrame(columns=["tracklet_id", *FEATURE_COLUMNS])
    p = {**tracklets.DEFAULT_PARAMS, **(link_params or {})}
    cands = cands.reset_index(drop=True)
    cols = [c for c in DET_COLUMNS if c in cands.columns]
    m = members[["tracklet_id", "candid", "kind"]].merge(cands[cols], on="candid", how="left")
    m = m.sort_values(["tracklet_id", "jd"]).reset_index(drop=True)
    # ZTF writes -999 for "no value". No catalogue star within range means "far" (60"), and an
    # unknown star/galaxy score becomes the uninformative 0.5, so statistics are not wrecked.
    m["distpsnr1"] = m["distpsnr1"].where(m["distpsnr1"] > -900, 60.0)
    m["sgscore1"] = m["sgscore1"].where(m["sgscore1"] > -900, 0.5)

    # ambiguity: degree of each candidate in the linker's candidate-edge graph
    E = tracklets.find_edges(cands["jd"].to_numpy(float), cands["ra"].to_numpy(float),
                             cands["dec"].to_numpy(float), cands["pid"].to_numpy(), p)
    deg = np.bincount(np.concatenate([E["i"].to_numpy(), E["j"].to_numpy()]), minlength=len(cands))
    m["deg"] = pd.Series(deg, index=cands["candid"]).reindex(m["candid"]).to_numpy()

    g = m.groupby("tracklet_id", sort=True)
    out = pd.DataFrame({
        "n_det": g.size(), "kind_code": g["kind"].first().map(KIND_CODE),
        "span_min": (g["jd"].max() - g["jd"].min()) * 1440.0,
        "drb_min": g["drb"].min(), "drb_mean": g["drb"].mean(), "rb_min": g["rb"].min(),
        "rb_mean": g["rb"].mean(), "elong_max": g["elong"].max(), "fwhm_max": g["fwhm"].max(),
        "fwhm_ratio": g["fwhm"].max() / g["fwhm"].min().clip(lower=0.1),
        "scorr_min": g["scorr"].min(), "nbad_max": g["nbad"].max(), "nneg_max": g["nneg"].max(),
        "dmag": g["magpsf"].max() - g["magpsf"].min(), "mag_mean": g["magpsf"].mean(),
        "n_filters": g["fid"].nunique(), "distpsnr1_min": g["distpsnr1"].min(),
        "sgscore1_max": g["sgscore1"].max(), "ndethist_max": g["ndethist"].max(),
        "mag_minus_lim": g["magpsf"].mean() - g["diffmaglim"].mean(),
        "deg_min": g["deg"].min(), "deg_max": g["deg"].max(), "deg_mean": g["deg"].mean(),
    })
    first, last = g.first(), g.last()
    dt_days = ((last["jd"] - first["jd"]).clip(lower=1e-6))
    x, y = sky_offsets_arcsec(last["ra"].to_numpy(), last["dec"].to_numpy(),
                              first["ra"].to_numpy(), first["dec"].to_numpy())
    sep_deg = np.hypot(x, y) / 3600.0
    out["rate_deg_day"] = sep_deg / dt_days
    out["pair_score"] = np.abs(np.log10(out["rate_deg_day"].clip(lower=1e-6) / p["rate_prior"]))
    # deviation of the middle detection from the straight line first -> last (triples and chains)
    mid = m[m.groupby("tracklet_id").cumcount() == (m.groupby("tracklet_id")["jd"].transform("size") // 2)]
    mid = mid.set_index("tracklet_id")
    mx, my = sky_offsets_arcsec(mid["ra"].reindex(out.index).to_numpy(), mid["dec"].reindex(out.index).to_numpy(),
                                first["ra"].to_numpy(), first["dec"].to_numpy())
    tf = ((mid["jd"].reindex(out.index) - first["jd"]) / (last["jd"] - first["jd"]).clip(lower=1e-6)).to_numpy()
    resid = np.hypot(mx - tf * x, my - tf * y)
    out["resid_mid_arcsec"] = np.where(out["n_det"] >= 3, resid, 0.0)
    gaps = m.groupby("tracklet_id")["jd"].apply(lambda s: float(np.diff(s.to_numpy()).max()) * 1440.0
                                                if len(s) > 1 else 0.0)
    out["max_gap_min"] = gaps.reindex(out.index).to_numpy()
    # local density of candidates around the tracklet start
    tree = cKDTree(_unit(cands["ra"].to_numpy(float), cands["dec"].to_numpy(float)))
    chord = 2 * np.sin(np.radians(DENSITY_RADIUS_DEG) / 2)
    counts = tree.query_ball_point(_unit(first["ra"].to_numpy(), first["dec"].to_numpy()), chord, return_length=True)
    out["density_per_deg2"] = np.asarray(counts) / (np.pi * DENSITY_RADIUS_DEG ** 2)
    out = out.reset_index()
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].astype(float)
    return out[["tracklet_id", *FEATURE_COLUMNS]]
