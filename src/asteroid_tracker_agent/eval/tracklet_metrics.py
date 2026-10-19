"""Scoring for the blind baseline: candidate selection and within-night tracklet linking.

Unblinded data (truth columns) are used ONLY here. Every metric states its denominator.

Definitions
- known alert: truth_known (numbered asteroid, verified); stationary alert: truth_stationary;
  unlabelled: neither. Unlabelled alerts are never counted as correct or wrong.
- findable object-night: a known object with alerts from at least 2 different exposures (pid) among
  the CANDIDATES of that night (so the candidate filter's losses are reported separately).
- A tracklet is judged by its labelled members only:
    pure          >= 2 known members, all one object, no stationary member
    wrong         known members from >= 2 objects, or any stationary member
    one_known     exactly 1 known member (the rest unlabelled): cannot be judged
    unlabelled    no known member and no stationary member
- An object-night is recovered if some tracklet contains >= 2 of its candidate alerts and is `pure`.
- Alert recall: share of known candidate alerts in findable object-nights that sit in a pure
  tracklet of their own object.
- Purity: pure / (pure + wrong), over tracklets that can be judged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def candidate_stage(night_df: pd.DataFrame, cand_candids: set) -> dict:
    is_c = night_df["candid"].isin(cand_candids)
    known, stat = night_df["truth_known"], night_df["truth_stationary"]
    unl = ~known & ~stat
    return {
        "alerts": len(night_df), "candidates": int(is_c.sum()),
        "known_alerts": int(known.sum()), "known_in_candidates": int((known & is_c).sum()),
        "known_recall": float((known & is_c).sum() / max(known.sum(), 1)),
        "stationary_alerts": int(stat.sum()), "stationary_in_candidates": int((stat & is_c).sum()),
        "unlabelled_alerts": int(unl.sum()), "unlabelled_in_candidates": int((unl & is_c).sum()),
    }


def classify_tracklets(members: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per tracklet with its label class.

    `truth` must have candid, truth_known, truth_name, truth_stationary.
    """
    if members.empty:
        return pd.DataFrame(columns=["tracklet_id", "n_det", "kind", "n_known", "n_objects",
                                     "n_stationary", "cls", "name"])
    m = members.merge(truth[["candid", "truth_known", "truth_name", "truth_stationary"]],
                      on="candid", how="left")
    g = m.groupby("tracklet_id")
    out = pd.DataFrame({
        "n_det": g["candid"].size(), "kind": g["kind"].first(),
        "n_known": g["truth_known"].sum().astype(int),
        "n_objects": g["truth_name"].nunique(),
        "n_stationary": g["truth_stationary"].sum().astype(int),
        "name": g["truth_name"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
    }).reset_index()
    cls = np.full(len(out), "unlabelled", dtype=object)
    cls[(out["n_known"] == 1).to_numpy() & (out["n_stationary"] == 0).to_numpy()] = "one_known"
    wrong = (out["n_objects"] >= 2) | (out["n_stationary"] > 0)
    pure = (out["n_known"] >= 2) & (out["n_objects"] == 1) & (out["n_stationary"] == 0)
    cls[pure.to_numpy()] = "pure"
    cls[wrong.to_numpy()] = "wrong"
    out["cls"] = cls
    return out


def object_nights(night_df: pd.DataFrame, cand_candids: set, members: pd.DataFrame,
                  tracks: pd.DataFrame) -> pd.DataFrame:
    """Findable object-nights and whether each was recovered."""
    k = night_df[night_df["truth_known"] & night_df["candid"].isin(cand_candids)]
    g = k.groupby("truth_name")
    on = pd.DataFrame({"n_pids": g["pid"].nunique(), "n_alerts": g.size(),
                       "mag": g["magpsf"].median()}).reset_index()
    findable = on[on["n_pids"] >= 2].copy()
    pure_ids = set(tracks.loc[tracks["cls"] == "pure", "tracklet_id"])
    mem = members[members["tracklet_id"].isin(pure_ids)].merge(
        night_df[["candid", "truth_name"]], on="candid")
    counts = mem.groupby(["tracklet_id", "truth_name"]).size().reset_index(name="n")
    recovered_names = set(counts.loc[counts["n"] >= 2, "truth_name"])
    findable["recovered"] = findable["truth_name"].isin(recovered_names)
    return findable


def alert_recall(night_df: pd.DataFrame, cand_candids: set, members: pd.DataFrame,
                 tracks: pd.DataFrame, findable: pd.DataFrame) -> dict:
    k = night_df[night_df["truth_known"] & night_df["candid"].isin(cand_candids)
                 & night_df["truth_name"].isin(findable["truth_name"])]
    pure_ids = set(tracks.loc[tracks["cls"] == "pure", "tracklet_id"])
    mp = members[members["tracklet_id"].isin(pure_ids)].merge(
        night_df[["candid", "truth_name"]].rename(columns={"truth_name": "mem_name"}), on="candid")
    tr_name = tracks.set_index("tracklet_id")["name"]
    mp = mp[mp["mem_name"] == mp["tracklet_id"].map(tr_name)]
    hit = k["candid"].isin(set(mp["candid"]))
    # All known candidate alerts, including objects seen in only one exposure (not linkable
    # within a night): the honest ceiling on what within-night linking can ever cover.
    k_all = night_df[night_df["truth_known"] & night_df["candid"].isin(cand_candids)]
    mp_all = members[members["tracklet_id"].isin(pure_ids)].merge(
        night_df[["candid", "truth_name"]].rename(columns={"truth_name": "mem_name"}), on="candid")
    mp_all = mp_all[mp_all["mem_name"] == mp_all["tracklet_id"].map(tr_name)]
    hit_all = k_all["candid"].isin(set(mp_all["candid"]))
    return {"findable_alerts": len(k), "findable_alerts_in_pure": int(hit.sum()),
            "alert_recall": float(hit.sum() / max(len(k), 1)),
            "known_candidate_alerts": len(k_all), "known_candidate_alerts_in_pure": int(hit_all.sum()),
            "alert_recall_all": float(hit_all.sum() / max(len(k_all), 1))}


def evaluate_night(night_df: pd.DataFrame, cand_candids: set, members: pd.DataFrame) -> dict:
    """Everything for one night: returns summary dict plus the per-object table."""
    tracks = classify_tracklets(members, night_df)
    findable = object_nights(night_df, cand_candids, members, tracks)
    k_all = night_df[night_df["truth_known"]]
    findable_alerts_all = k_all.groupby("truth_name")["pid"].nunique()
    n_findable_unfiltered = int((findable_alerts_all >= 2).sum())
    counts = tracks["cls"].value_counts().to_dict() if len(tracks) else {}
    judged = counts.get("pure", 0) + counts.get("wrong", 0)
    out = candidate_stage(night_df, cand_candids)
    out.update({
        "tracklets": len(tracks),
        "tracklets_pure": counts.get("pure", 0), "tracklets_wrong": counts.get("wrong", 0),
        "tracklets_one_known": counts.get("one_known", 0),
        "tracklets_unlabelled": counts.get("unlabelled", 0),
        "purity": float(counts.get("pure", 0) / judged) if judged else float("nan"),
        "findable_object_nights": len(findable),
        "findable_object_nights_before_filter": n_findable_unfiltered,
        "recovered_object_nights": int(findable["recovered"].sum()) if len(findable) else 0,
        "object_recall": float(findable["recovered"].mean()) if len(findable) else float("nan"),
    })
    out.update(alert_recall(night_df, cand_candids, members, tracks, findable))
    return {"summary": out, "findable": findable, "tracks": tracks}


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for the mean of a 0/1 (or numeric) array; resamples items."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return (float(values.mean()), float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))
