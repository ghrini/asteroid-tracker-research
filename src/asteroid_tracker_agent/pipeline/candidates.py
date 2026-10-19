"""Stage 1: which alerts could be a moving object? (blind: no labels)

Rules, from measurements on the tune nights (known asteroids, 156,630 alerts):
- positive difference detection (isdiffpos);
- short alert history: ndethist <= 5 (99% of known movers have <= 2; a long history means a fixed
  source). Cost: about 1% of known asteroids that pass over a fixed star have long histories and
  are lost here;
- deep-learning real/bogus score drb >= 0.5 (5% of known movers are below 0.98, almost none below
  0.5; rb alone is much less discriminative: median 0.81).
"""
from __future__ import annotations

import pandas as pd

from asteroid_tracker_agent.pipeline.blind import assert_blind

DEFAULT_PARAMS = {"drb_min": 0.5, "ndethist_max": 5}


def select_candidates(df: pd.DataFrame, drb_min: float = DEFAULT_PARAMS["drb_min"],
                      ndethist_max: int = DEFAULT_PARAMS["ndethist_max"]) -> pd.DataFrame:
    """Rows that pass the candidate rules (index preserved)."""
    assert_blind(df)
    keep = (df["isdiffpos"].fillna(False).astype(bool)
            & (df["ndethist"].fillna(1e9) <= ndethist_max)
            & (df["drb"].fillna(df["rb"]).fillna(0.0) >= drb_min))
    return df[keep]
