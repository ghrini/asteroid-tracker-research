"""Scoring for two-night linking (reads truth; used only for evaluation).

Definitions
- A *link* joins an object (tracklet or single detection) on night A to one on night B. Judged by
  its known members: `pure` if the known members on both sides are the same single object,
  `wrong` if they name two different objects or include a stationary alert, `unjudged` if one
  side has no known member.
- *Linkable object*: a known object with candidate alerts on BOTH nights and a within-night
  tracklet-capable arc (>= 2 different exposures) on at least one night, i.e. extrapolation has a
  velocity to work with. *Both-nights object*: same without the arc condition (the ceiling).
- An object is *recovered* if a pure link names it.
- *Coverage*: share of all known candidate alerts (both nights) that sit in a pure within-night
  tracklet OR in a pure link of their own object. Reported with and without links, so the gain from
  multi-night linking is explicit.
"""
from __future__ import annotations

import pandas as pd

from asteroid_tracker_agent.eval import tracklet_metrics as tm


def _names(candids, lookup):
    return lookup.reindex(list(candids)).dropna()


def classify_links(links: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per link: cls in {pure, wrong, unjudged}, name, sizes."""
    if links.empty:
        return pd.DataFrame(columns=["link_id", "cls", "name", "n_a", "n_b", "kind_a", "kind_b"])
    name = truth.set_index("candid")["truth_name"]
    stat = truth.set_index("candid")["truth_stationary"]
    rows = []
    for link_id, g in links.groupby("link_id"):
        a, b = g[g["side"] == "A"], g[g["side"] == "B"]
        na, nb = _names(a["candid"], name), _names(b["candid"], name)
        allnames = set(na) | set(nb)
        any_stat = bool(stat.reindex(g["candid"]).fillna(False).any())
        if len(allnames) >= 2 or any_stat:
            cls, nm = "wrong", None
        elif len(na) and len(nb):
            cls, nm = "pure", next(iter(allnames))
        else:
            cls, nm = "unjudged", None
        rows.append({"link_id": link_id, "cls": cls, "name": nm, "n_a": len(a), "n_b": len(b),
                     "kind_a": a["kind"].iloc[0], "kind_b": b["kind"].iloc[0]})
    return pd.DataFrame(rows)


def evaluate_block(block_df: pd.DataFrame, cand_candids: set, members_a: pd.DataFrame,
                   members_b: pd.DataFrame, links: pd.DataFrame, night_a: str, night_b: str) -> dict:
    cands = block_df[block_df["candid"].isin(cand_candids)]
    known = cands[cands["truth_known"]]
    per_night = {n: known[known["night"] == n] for n in (night_a, night_b)}

    # objects with candidate alerts on both nights
    pa = per_night[night_a].groupby("truth_name")["pid"].nunique()
    pb = per_night[night_b].groupby("truth_name")["pid"].nunique()
    both = pa.index.intersection(pb.index)
    both_obj = pd.DataFrame({"pids_a": pa.reindex(both), "pids_b": pb.reindex(both)})
    linkable_names = set(both_obj[(both_obj["pids_a"] >= 2) | (both_obj["pids_b"] >= 2)].index)

    lk = classify_links(links, block_df)
    pure_names = set(lk.loc[lk["cls"] == "pure", "name"]) if len(lk) else set()
    n_pure = int((lk["cls"] == "pure").sum()) if len(lk) else 0
    n_wrong = int((lk["cls"] == "wrong").sum()) if len(lk) else 0
    n_unjudged = int((lk["cls"] == "unjudged").sum()) if len(lk) else 0

    # coverage with and without links
    covered_within = set()
    for night, mem in ((night_a, members_a), (night_b, members_b)):
        d = block_df[block_df["night"] == night]
        tracks = tm.classify_tracklets(mem, d)
        pure_ids = set(tracks.loc[tracks["cls"] == "pure", "tracklet_id"]) if len(tracks) else set()
        if pure_ids:
            m = mem[mem["tracklet_id"].isin(pure_ids)].merge(
                d[["candid", "truth_name"]].rename(columns={"truth_name": "mem_name"}), on="candid")
            tr_name = tracks.set_index("tracklet_id")["name"]
            m = m[m["mem_name"] == m["tracklet_id"].map(tr_name)]
            covered_within |= set(m["candid"])
    covered_links = set()
    if len(lk) and pure_names:
        pure_ids = set(lk.loc[lk["cls"] == "pure", "link_id"])
        lm = links[links["link_id"].isin(pure_ids)].merge(
            block_df[["candid", "truth_name"]].rename(columns={"truth_name": "mem_name"}), on="candid")
        lm = lm.merge(lk[["link_id", "name"]], on="link_id")
        lm = lm[lm["mem_name"] == lm["name"]]
        covered_links = set(lm["candid"])
    known_ids = set(known["candid"])
    n_known = max(len(known_ids), 1)
    cov_w = len(known_ids & covered_within) / n_known
    cov_all = len(known_ids & (covered_within | covered_links)) / n_known

    kinds = lk["kind_a"] + "-" + lk["kind_b"] if len(lk) else pd.Series(dtype=str)
    return {
        "known_candidate_alerts": len(known_ids),
        "both_nights_objects": len(both_obj), "linkable_objects": len(linkable_names),
        "recovered_linkable": len(linkable_names & pure_names),
        "linkable_recall": len(linkable_names & pure_names) / max(len(linkable_names), 1),
        "both_nights_recall": len(set(both_obj.index) & pure_names) / max(len(both_obj), 1),
        "links": len(lk), "links_pure": n_pure, "links_wrong": n_wrong, "links_unjudged": n_unjudged,
        "link_purity": n_pure / max(n_pure + n_wrong, 1) if (n_pure + n_wrong) else float("nan"),
        "coverage_within_night_only": cov_w, "coverage_with_links": cov_all,
        "coverage_gain": cov_all - cov_w,
        "link_kinds": kinds.value_counts().to_dict() if len(kinds) else {},
    }
