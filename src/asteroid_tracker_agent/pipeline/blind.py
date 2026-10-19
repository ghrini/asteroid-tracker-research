"""Hide-and-seek: the pipeline must not see the labels it is scored on.

`hide_labels` removes every column that names or defines the truth, so a pipeline stage written
against the blinded frame cannot leak. Scoring code keeps the original (unblinded) frame and joins
on `candid`.

Hidden columns:
- ssnamenr, ssdistnr, ssmagnr: ZTF's own known-asteroid match (this IS the label).
- truth_*: derived labels.
- syn_*, synthetic: injection bookkeeping.
- night, split are kept (they are scheduling information, not truth).

NOT hidden, deliberately: ndethist, jdstarthist, ncovhist, n_prv_candidates. A real pipeline would
use alert history to discard stationary variables, so candidate filters may use it. But note that
`truth_stationary` is defined from the same fields, so "stationary alerts are rejected" is trivially
true and is NOT evidence of skill; the meaningful tests are on tracklet linking and purity.
"""
from __future__ import annotations

import pandas as pd

HIDDEN_COLUMNS = ["ssnamenr", "ssdistnr", "ssmagnr", "synthetic"]
HIDDEN_PREFIXES = ("truth_", "syn_")


def hide_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` without any label or label-derived column."""
    drop = [c for c in df.columns if c in HIDDEN_COLUMNS or c.startswith(HIDDEN_PREFIXES)]
    return df.drop(columns=drop)


def assert_blind(df: pd.DataFrame) -> None:
    """Raise if any hidden column is present (call at the top of every pipeline stage)."""
    leaked = [c for c in df.columns if c in HIDDEN_COLUMNS or c.startswith(HIDDEN_PREFIXES)]
    if leaked:
        raise ValueError(f"pipeline input contains label columns: {leaked}")
