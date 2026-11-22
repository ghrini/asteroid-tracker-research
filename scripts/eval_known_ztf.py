#!/usr/bin/env python3
"""
Known-object check on REAL measurements: the moving objects the imaging chain found in real ZTF pictures
(`scripts/eval_imaging_ztf.py`, results in runs/imaging_ztf/<target>_<night>/) are identified with JPL's
Small-Body Identification service (`observing/known.py`), and the names are compared with the independent
assignment made by the evaluation (per-picture JPL Horizons positions within 2").

Two variations of the same real measurements:
- control: every time moved by +1 day. The real asteroids are then far from the measured positions, so
  nothing should be identified (a false identification would show here);
- offset: every position moved 30" (as if the catalogue orbit were 30" off, as for a poorly observed
  object). The right object should come out as "possibly_known", not "known" and not another object.

Network: JPL sb_ident (public, anonymous; station code I41 only). Answers are cached in
data/real_imaging/<run>/sbident/. Results: runs/known_ztf/results.csv and summary.json.

Usage:
    python scripts/eval_known_ztf.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from astropy.time import Time

from asteroid_tracker_agent.observing.known import IdentifyConfig, JplSmallBodyIdent, identify
from asteroid_tracker_agent.utils.geometry import offset_to_sky


def measurements(run: Path) -> pd.DataFrame:
    m = pd.read_csv(run / "measurements.csv")
    jd = Time([s.rstrip("Z") for s in m["obs_time_utc"]], format="isot", scale="utc").jd
    return pd.DataFrame({"object": m["track"], "jd_mid": jd, "ra": m["ra_deg"], "dec": m["dec_deg"],
                         "sigma_arcsec": m["sigma_arcsec"]})


def main():
    ap = argparse.ArgumentParser(description="Known-object identification on real ZTF measurements")
    ap.add_argument("--runs", default="runs/imaging_ztf")
    ap.add_argument("--data-dir", default="data/real_imaging")
    ap.add_argument("--out", default="runs/known_ztf")
    ap.add_argument("--vmag-lim", type=float, default=21.5)
    ap.add_argument("--shift-days", type=float, default=1.0, help="time shift of the control")
    ap.add_argument("--offset-arcsec", type=float, default=30.0, help="position offset of the 'offset' case")
    args = ap.parse_args()

    cfg = IdentifyConfig()
    rows, queries = [], 0
    for run in sorted(p for p in Path(args.runs).iterdir() if p.is_dir() and "_pe" not in p.name):
        summary = json.loads((run / "summary.json").read_text())
        truth = {f"L{k['track']:05d}": k["object"] for k in summary["known_objects"] if k["found"]}
        m = measurements(run)
        src = JplSmallBodyIdent(mpc_code="I41", vmag_lim=args.vmag_lim,
                                cache_dir=Path(args.data_dir) / run.name / "sbident")
        a = args.offset_arcsec / 2 ** 0.5
        ra_o, dec_o = offset_to_sky(m["ra"].to_numpy(float), m["dec"].to_numpy(float), a, a)
        cases = (("real", m, "known"), ("control", m.assign(jd_mid=m["jd_mid"] + args.shift_days), None),
                 ("offset", m.assign(ra=ra_o, dec=dec_o), "possibly_known"))
        for label, mm, want in cases:
            ident = identify(mm, src, cfg, group_col=None)
            for _, r in ident.iterrows():
                expect = truth.get(r["object"], "") if want else ""
                if expect:
                    ok = r["identification"] == want and r["known_as"] == expect
                else:
                    ok = r["identification"] == "unknown"
                rows.append({"run": run.name, "case": label, "object": r["object"], "expected": expect or "(none)",
                             "identification": r["identification"], "known_as": r["known_as"],
                             "sep_arcsec": r["known_sep_arcsec"], "rate_diff_arcsec_h": r["known_rate_diff_arcsec_h"],
                             "chance": r["known_chance"], "correct": bool(ok), "note": r["identification_note"]})
        queries += src.queries
    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(res.drop(columns=["note"]).to_string(index=False))
    real, ctrl, off = (res[res["case"] == c] for c in ("real", "control", "offset"))
    known = real[real["identification"] == "known"]
    summ = {"objects": len(real), "identified_correctly": int(real["correct"].sum()),
            "wrong_or_missed": real.loc[~real["correct"], ["run", "object", "identification", "known_as"]].to_dict("records"),
            "max_sep_arcsec_known": float(known["sep_arcsec"].max()),
            "max_rate_diff_arcsec_h_known": float(known["rate_diff_arcsec_h"].max()),
            "control_shift_days": args.shift_days, "control_objects": len(ctrl),
            "control_false_identifications": int((~ctrl["correct"]).sum()),
            "offset_arcsec": args.offset_arcsec, "offset_possibly_known_correct": int(off["correct"].sum()),
            "offset_results": off[["run", "object", "identification", "known_as", "sep_arcsec", "chance"]].to_dict("records"),
            "network_queries": queries, "config": vars(cfg)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(f"\nreal: {summ['identified_correctly']} of {summ['objects']} identified correctly (largest distance "
          f"{summ['max_sep_arcsec_known']:.2f}\"); control (+{args.shift_days:g} d): "
          f"{summ['control_false_identifications']} false identifications of {len(ctrl)}; offset {args.offset_arcsec:g}\": "
          f"{summ['offset_possibly_known_correct']} of {len(off)} possibly_known as the right object; {queries} JPL queries")


if __name__ == "__main__":
    main()
