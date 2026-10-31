"""Triage dataset: tracklets from the blind pipeline, their features, and their truth labels.

Labels come only from `eval.tracklet_metrics.classify_tracklets` and are attached AFTER the blind
pipeline has run. Judgeable tracklets are `pure` (1) and `wrong` (0); `one_known` and `unlabelled`
cannot be judged and are excluded from scoring (never counted as errors).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from asteroid_tracker_agent.data import injection, window
from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.pipeline import candidates, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels
from asteroid_tracker_agent.triage.features import tracklet_table


@dataclass
class NightData:
    night: str
    split: str
    cands: pd.DataFrame        # blind candidates
    members: pd.DataFrame      # tracklet membership (blind)
    table: pd.DataFrame        # features + labels, one row per tracklet


def build_night(night: str, preset: str = "wide", synthetic: pd.DataFrame | None = None) -> NightData:
    """Run the blind pipeline on one night and label the tracklets.

    `synthetic`: optional synthetic alerts (all nights; the rows for `night` are mixed in) so that
    injected movers go through exactly the same pipeline as real alerts.
    """
    full = window.load_night(night)
    if synthetic is not None:
        full = injection.mix_into_night(full, synthetic[synthetic["night"] == night])
    blind = hide_labels(full)
    cands = candidates.select_candidates(blind).reset_index(drop=True)
    params = tracklets.PRESETS[preset]
    members = tracklets.link_night(cands, **params)
    feats = tracklet_table(cands, members, params)
    labels = tm.classify_tracklets(members, full)[["tracklet_id", "cls", "name"]]
    table = feats.merge(labels, on="tracklet_id", how="left")
    table.insert(0, "night", night)
    table.insert(1, "split", window.SPLITS[night])
    table["y"] = table["cls"].map({"pure": 1, "wrong": 0})  # NaN = cannot be judged
    return NightData(night, window.SPLITS[night], cands, members, table)


def build_split(split: str, preset: str = "wide", synthetic: pd.DataFrame | None = None) -> list[NightData]:
    return [build_night(n, preset, synthetic) for n in window.WINDOW_NIGHTS if window.SPLITS[n] == split]


def judged(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["y"].notna()].copy()
