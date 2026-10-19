"""Command-line parameter overrides: "--set name=value" items to a dict with sensible types."""
from __future__ import annotations


def parse_sets(items) -> dict:
    out = {}
    for item in items or []:
        key, val = item.split("=", 1)
        try:
            out[key] = int(val)
        except ValueError:
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = {"true": True, "false": False}.get(val.lower(), val)
    return out
