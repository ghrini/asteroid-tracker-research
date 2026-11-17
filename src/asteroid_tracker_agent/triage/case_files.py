"""Case files: the compact JSON an agent sees for one tracklet.

Contains only what the blind pipeline knew (detections, fitted motion, photometry, ambiguity,
local density). No label, no truth, no known-object cross-match. The same underlying numbers feed
the non-LLM baselines, which also get a few alert fields left out here (ndethist, scorr, nbad, nneg, pair
score); retraining on the case-file information only gave the same baseline result. `tracklet_id` happens
to correlate with the linker's pair score and should be dropped from the next case-file version.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from asteroid_tracker_agent.triage.dataset import NightData
from asteroid_tracker_agent.utils.geometry import sky_offsets_arcsec

BAND = {1: "g", 2: "r", 3: "i"}


def _r(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if (not math.isfinite(x) or x <= -900) else round(x, nd)  # -999 = "no value" in ZTF


def build_case(nd: NightData, tracklet_id: int, _index: dict | None = None) -> dict:
    """Case file for one tracklet of one night. `_index` (candid -> row) speeds up bulk use."""
    mem = nd.members[nd.members["tracklet_id"] == tracklet_id]
    cands = nd.cands.set_index("candid", drop=False)
    d = cands.loc[mem["candid"].to_numpy()].sort_values("jd")
    feat = nd.table[nd.table["tracklet_id"] == tracklet_id].iloc[0]
    t0 = float(d["jd"].iloc[0])
    ra0, dec0 = float(d["ra"].iloc[0]), float(d["dec"].iloc[0])
    dets = []
    for r in d.itertuples():
        x, y = sky_offsets_arcsec(r.ra, r.dec, ra0, dec0)
        dets.append({
            "t_min": _r((r.jd - t0) * 1440.0, 1), "dx_arcsec": _r(x, 1), "dy_arcsec": _r(y, 1),
            "mag": _r(r.magpsf, 2), "band": BAND.get(int(r.fid), str(r.fid)), "sigma_mag": _r(r.sigmapsf, 2),
            "real_bogus_deep": _r(r.drb, 3), "real_bogus": _r(r.rb, 2), "elongation": _r(r.elong, 2),
            "fwhm_arcsec": _r(r.fwhm, 2), "dist_to_catalog_star_arcsec": _r(r.distpsnr1, 1),
            "star_galaxy_score": _r(r.sgscore1, 2), "limiting_mag": _r(r.diffmaglim, 2)})
    case = {
        "tracklet_id": int(tracklet_id), "night": nd.night, "kind": ["pair", "triple", "chain"][min(int(feat["n_det"]), 4) - 2],
        "n_detections": int(feat["n_det"]),
        "detections": dets,
        "motion": {"rate_deg_per_day": _r(feat["rate_deg_day"], 3), "span_min": _r(feat["span_min"], 1),
                   "max_gap_min": _r(feat["max_gap_min"], 1),
                   "middle_point_off_straight_line_arcsec": _r(feat["resid_mid_arcsec"], 1) if feat["n_det"] >= 3 else None},
        "photometry": {"mag_change": _r(feat["dmag"], 2), "n_filters": int(feat["n_filters"]),
                       "mean_mag_minus_limiting_mag": _r(feat["mag_minus_lim"], 2)},
        "ambiguity": {"other_possible_partners_per_detection_min": int(feat["deg_min"]),
                      "other_possible_partners_per_detection_max": int(feat["deg_max"]),
                      "note": "counts all candidate links the linker allowed for these detections, including this one"},
        "environment": {"candidate_alerts_per_sq_deg_nearby": _r(feat["density_per_deg2"], 1)},
    }
    return case


def case_json(case: dict) -> str:
    return json.dumps(case, separators=(",", ":"))


def sample_cases(nds: list[NightData], n_per_class: int, seed: int = 0, extra_pure_by_rate: dict | None = None):
    """Stratified sample of judged tracklets: `n_per_class` pure and wrong (real), plus optional pure
    synthetic ones. Returns a DataFrame of (night, tracklet_id, y, kind_of_sample, inj_rate)."""
    rng = np.random.default_rng(seed)
    t = pd.concat([nd.table.assign(_nd=i) for i, nd in enumerate(nds)], ignore_index=True)
    t["syn_id"] = t["name"].fillna("").str.extract(r"^SYN(\d+)$")[0].astype(float)
    real = t[t["y"].notna() & t["syn_id"].isna()]
    parts = []
    for y, label in ((1, "real_pure"), (0, "real_wrong")):
        pool = real[real["y"] == y]
        pick = pool.iloc[rng.choice(len(pool), size=min(n_per_class, len(pool)), replace=False)]
        parts.append(pick.assign(sample=label, inj_rate=np.nan))
    if extra_pure_by_rate:
        syn = t[(t["cls"] == "pure") & t["syn_id"].notna()]
        for rate, n in extra_pure_by_rate["by_rate"].items():
            pool = syn[syn["syn_id"].map(extra_pure_by_rate["rate_of"]) == rate]
            pick = pool.iloc[rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
            parts.append(pick.assign(sample="synthetic_pure", inj_rate=rate))
    out = pd.concat(parts, ignore_index=True)
    return out
