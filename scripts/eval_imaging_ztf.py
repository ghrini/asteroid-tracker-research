#!/usr/bin/env python3
"""
Run the picture-to-measurement chain on REAL public ZTF pictures of a known asteroid and compare the
measured positions with NASA JPL.

Steps (network: IRSA, the ESA Gaia archive and JPL; all public and anonymous):
1. find the ZTF exposures that covered the asteroid on one night (IRSA Moving Object Search Tool);
2. download small cut-outs around ONE fixed sky position, so the asteroid moves through the pictures
   the way it would through a telescope's fixed field;
3. fetch Gaia DR3 reference stars for the field, moved to the date with their proper motions;
4. run the chain exactly as for any camera's pictures (no ZTF catalogue or ZTF measurements are used;
   the ZTF header pointing is only the starting guess, optionally spoiled with --pointing-error);
5. ask JPL which known asteroids were in the field (Small-Body Identification) and where each one was at
   every mid-exposure time (Horizons: astrometric RA/Dec as seen from ZTF, station I41);
6. score: which known objects were found, how far the measured positions are from JPL's, and which
   moving objects found are not known objects (unexplained: possible false detections or unknown objects).

Downloads go to data/real_imaging/<target>_<night>/ (gitignored) and are reused on later runs.
Results go to runs/imaging_ztf/<target>_<night>/ (measurements.csv, TEST-only report.psv, comparison.csv,
summary.json) and a figure to docs/figures/.

Usage:
    python scripts/eval_imaging_ztf.py --target 2700 --night 2461285
    python scripts/eval_imaging_ztf.py --target 1800 --night 2461256 --pointing-error 40
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from asteroid_tracker_agent.imaging import catalog, pipeline
from asteroid_tracker_agent.imaging.frames import read_fits
from asteroid_tracker_agent.imaging.projection import std_to_radec
from asteroid_tracker_agent.interfaces.ztf_interface import ZTFInterface
from asteroid_tracker_agent.pipeline import ades
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec

STATION = "I41"                    # Palomar Mountain--ZTF
SB_IDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
ZTF_SCALE = 1.012                  # arcsec per pixel


# ------------------------------------------------------------------ data
def night_exposures(target: str, night: int, cache: Path) -> pd.DataFrame:
    """One row per ZTF exposure that covered the target on the night starting at JD `night` + 0.5."""
    if cache.exists():
        return pd.read_csv(cache)
    z = ZTFInterface(data_dir=cache.parent)
    lookback = (z._jd_now() - 60.0) - night + 2.0
    rows = z.query_target_data(target, lookback_days=lookback, max_results=10000)
    df = pd.DataFrame(rows or [])
    if df.empty:
        raise SystemExit(f"no ZTF exposures of {target} found")
    df = df[(df["obsjd"] - 0.5).astype(int) == night]
    df = df.sort_values(["expid", "dist_ctr"]).drop_duplicates("expid").sort_values("obsjd")
    if len(df) < 3:
        raise SystemExit(f"only {len(df)} exposures of {target} on night {night}; need 3")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def field_centre(df: pd.DataFrame) -> tuple[float, float]:
    ra = np.radians(df["ra_obj"].to_numpy(float))
    return float(np.degrees(np.arctan2(np.sin(ra).mean(), np.cos(ra).mean())) % 360.0), float(df["dec_obj"].mean())


def download_cutouts(df: pd.DataFrame, centre, size_arcsec: int, out: Path) -> list[Path]:
    rows = df.to_dict(orient="records")
    for r in rows:
        r["_target_ra_deg"], r["_target_dec_deg"] = centre
    paths = ZTFInterface(data_dir=out).download_selected_images(rows, list(range(len(rows))), cutout_arcsec=size_arcsec)
    return [Path(p) for p in paths]


def sexagesimal(ra: float, dec: float) -> tuple[str, str]:
    """sb_ident wants hh-mm-ss.ss and dd-mm-ss.s with an M prefix for negative declinations."""
    h = ra / 15.0
    hh, mm = int(h), int((h - int(h)) * 60)
    ss = (h - hh - mm / 60.0) * 3600.0
    sign, d = ("M" if dec < 0 else ""), abs(dec)
    dd, dm = int(d), int((d - int(d)) * 60)
    ds = (d - dd - dm / 60.0) * 3600.0
    return f"{hh:02d}-{mm:02d}-{ss:05.2f}", f"{sign}{dd:02d}-{dm:02d}-{ds:04.1f}"


def designation(sb_name: str) -> str:
    """'2700 Baikonur (1976 YP7)' -> '2700'; '(2019 AB12)' -> '2019 AB12'."""
    s = sb_name.strip()
    first = s.split()[0]
    if first.isdigit():
        return first
    return s[s.find("(") + 1:s.find(")")] if "(" in s and ")" in s else s


def known_objects(centre, half_width_deg: float, jd: float, vmag_lim: float, cache: Path) -> list[dict]:
    """Known asteroids in the field at time `jd` (JPL Small-Body Identification)."""
    if cache.exists():
        return json.loads(cache.read_text())
    ra_s, dec_s = sexagesimal(*centre)
    params = {"sb-kind": "a", "mpc-code": STATION, "obs-time": f"{jd:.6f}", "fov-ra-center": ra_s,
              "fov-dec-center": dec_s, "fov-ra-hwidth": f"{half_width_deg:.4f}", "fov-dec-hwidth": f"{half_width_deg:.4f}",
              "two-pass": "true", "suppress-first-pass": "true", "vmag-lim": f"{vmag_lim}"}
    resp = requests.get(SB_IDENT, params=params, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    out = [{"name": row[0], "designation": designation(row[0]), "v": float(row[6]) if row[6] else None}
           for row in data.get("data_second_pass", [])]
    cache.write_text(json.dumps(out, indent=1))
    return out


def horizons(desig: str, jds: list[float], cache: Path) -> pd.DataFrame:
    """Astrometric RA/Dec (deg), rates ("/h, RA rate includes cos dec) and V at each UTC Julian date."""
    if cache.exists():
        return pd.read_csv(cache)
    from astroquery.jplhorizons import Horizons

    eph = Horizons(id=desig, id_type="smallbody", location=STATION, epochs=list(jds)).ephemerides(quantities="1,3,9")
    df = pd.DataFrame({"jd": np.asarray(eph["datetime_jd"], float), "ra": np.asarray(eph["RA"], float),
                       "dec": np.asarray(eph["DEC"], float), "ra_rate": np.asarray(eph["RA_rate"], float),
                       "dec_rate": np.asarray(eph["DEC_rate"], float), "v": np.asarray(eph["V"], float)})
    # Horizons observer tables are in UTC; the times must come back as asked, or the comparison is off
    if not np.allclose(df["jd"].to_numpy(), np.asarray(jds), atol=0.5 / 86400.0):
        raise RuntimeError(f"Horizons times differ from the requested UTC times for {desig}")
    df.to_csv(cache, index=False)
    return df


# ------------------------------------------------------------------ scoring
def score(res, frames, objects: dict[str, pd.DataFrame], match_arcsec: float = 2.0):
    """Assign tracks to known objects; per-detection residuals; per-object summary; unexplained tracks."""
    rows, summary, used = [], [], set()
    tr = res.tracklets
    for name, eph in objects.items():
        eph = eph.assign(frame=range(len(eph)))
        in_pic = []
        for k, (f, sol) in enumerate(zip(frames, res.solutions, strict=True)):
            if sol is None:
                in_pic.append(False)
                continue
            x, y = sol.radec_to_pixel(eph["ra"].iloc[k], eph["dec"].iloc[k])
            ny, nx = f.data.shape
            in_pic.append(bool(8 <= x < nx - 8 and 8 <= y < ny - 8))
        best = None
        if len(tr):
            for tid, g in tr.groupby("track_id"):
                m = g.merge(eph, on="frame", suffixes=("", "_jpl"))
                if len(m):
                    sep = angular_sep_arcsec(m["ra"], m["dec"], m["ra_jpl"], m["dec_jpl"])
                    if np.median(sep) <= match_arcsec and (best is None or np.median(sep) < best[1]):
                        best = (tid, float(np.median(sep)))
        entry = {"object": name, "v_jpl": round(float(eph["v"].mean()), 2), "in_pictures": int(sum(in_pic)),
                 "rate_jpl_deg_day": round(float(np.hypot(eph["ra_rate"], eph["dec_rate"]).mean()) * 24 / 3600, 4)}
        if best is None:
            entry.update(found=False, track=None)
            # diagnosis: the nearest detection to JPL's position in each picture
            near = []
            for k in range(len(frames)):
                dk = res.detections[res.detections["frame"] == k] if len(res.detections) else pd.DataFrame()
                if in_pic[k] and len(dk):
                    sep = angular_sep_arcsec(dk["ra"], dk["dec"], eph["ra"].iloc[k], eph["dec"].iloc[k])
                    near.append(round(float(np.min(sep)), 2))
            entry["nearest_detection_arcsec"] = near
        else:
            tid = best[0]
            used.add(tid)
            g = tr[tr["track_id"] == tid].merge(eph, on="frame", suffixes=("", "_jpl"))
            cosd = np.cos(np.radians(g["dec_jpl"]))
            dra = ((g["ra"] - g["ra_jpl"] + 180.0) % 360.0 - 180.0) * cosd * 3600.0
            ddec = (g["dec"] - g["dec_jpl"]) * 3600.0
            sep = np.hypot(dra, ddec)
            for k in range(len(g)):
                rows.append({"object": name, "track": int(tid), "frame": int(g["frame"].iloc[k]),
                             "jd_mid": float(g["jd_mid"].iloc[k]), "band": g["band"].iloc[k],
                             "ra": float(g["ra"].iloc[k]), "dec": float(g["dec"].iloc[k]),
                             "ra_jpl": float(g["ra_jpl"].iloc[k]), "dec_jpl": float(g["dec_jpl"].iloc[k]),
                             "dra_arcsec": float(dra.iloc[k]), "ddec_arcsec": float(ddec.iloc[k]),
                             "sep_arcsec": float(sep.iloc[k]), "sigma_arcsec": float(g["sigma_arcsec"].iloc[k]),
                             "snr": float(g["snr"].iloc[k]), "mag": float(g["mag"].iloc[k]), "v_jpl": float(g["v"].iloc[k])})
            entry.update(found=True, track=int(tid), detections=len(g),
                         mean_error_arcsec=round(float(sep.mean()), 3), max_error_arcsec=round(float(sep.max()), 3),
                         mean_dra_arcsec=round(float(dra.mean()), 3), mean_ddec_arcsec=round(float(ddec.mean()), 3),
                         rate_measured_deg_day=round(float(g["rate_arcsec_s"].iloc[0]) * 86400 / 3600, 4),
                         mag_measured=round(float(g["mag"].mean()), 2))
        summary.append(entry)
    unexplained = sorted(set(tr["track_id"]) - used) if len(tr) else []
    return pd.DataFrame(rows), summary, unexplained


# ------------------------------------------------------------------ figure
def stretch(img):
    lo, hi = np.percentile(img, [5, 99.7])
    return np.arcsinh(np.clip((img - lo) / max(hi - lo, 1e-9), 0, None) * 10) / np.arcsinh(10)


def draw(path: Path, title: str, frames, res, objects, comparison, unexplained):
    show = [(n, e) for n, e in objects.items()]
    show += [(f"unexplained track {t}", None) for t in unexplained]
    if not show:
        return
    n = len(frames)
    fig, axes = plt.subplots(len(show), n, figsize=(2.2 * n, 2.5 * len(show) + 0.6), squeeze=False)
    half = 22
    for row, (name, eph) in enumerate(show):
        for k, f in enumerate(frames):
            ax = axes[row, k]
            ax.set_xticks([])
            ax.set_yticks([])
            sol = res.solutions[k]
            if sol is None:
                ax.set_title("not solved", fontsize=8)
                continue
            if eph is not None:
                cx, cy = sol.radec_to_pixel(eph["ra"].iloc[k], eph["dec"].iloc[k])
            else:
                g = res.tracklets[res.tracklets["track_id"] == int(name.split()[-1])]
                pts = g[g["frame"] == k]
                cx, cy = (pts["x"].iloc[0], pts["y"].iloc[0]) if len(pts) else (g["x"].mean(), g["y"].mean())
            x0, y0 = round(float(cx)) - half, round(float(cy)) - half
            ny, nx = f.data.shape
            cut = np.full((2 * half, 2 * half), np.nan)
            ys, xs = slice(max(y0, 0), min(y0 + 2 * half, ny)), slice(max(x0, 0), min(x0 + 2 * half, nx))
            if ys.stop > ys.start and xs.stop > xs.start:
                cut[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = f.data[ys, xs]
            fill = float(np.nanmedian(cut)) if np.isfinite(cut).any() else 0.0
            ax.imshow(stretch(np.nan_to_num(cut, nan=fill)), cmap="gray", origin="lower")
            if eph is not None:
                ax.plot(float(cx) - x0, float(cy) - y0, "+", color="#1f77b4", ms=14, mew=1.2)
                c = comparison[(comparison["object"] == name) & (comparison["frame"] == k)] if len(comparison) else []
                if len(c):
                    mx, my = sol.radec_to_pixel(c["ra"].iloc[0], c["dec"].iloc[0])
                    ax.add_patch(plt.Circle((float(mx) - x0, float(my) - y0), 4, fill=False, color="#ff7f0e", lw=1.4))
                    ax.set_xlabel(f"{c['sep_arcsec'].iloc[0]:.2f}\" from JPL", fontsize=8)
                else:
                    ax.set_xlabel("not measured", fontsize=8)
            else:
                ax.add_patch(plt.Circle((float(cx) - x0, float(cy) - y0), 4, fill=False, color="#d62728", lw=1.4))
            if row == 0:
                ax.set_title(f"{f.band} +{(f.jd_mid - frames[0].jd_mid) * 1440:.0f} min", fontsize=8)
            if k == 0:
                ax.set_ylabel(name if len(name) < 26 else name[:24] + "..", fontsize=8)
    fig.suptitle(title + "\nblue cross = JPL's position, orange circle = this pipeline's measurement "
                 "(cut-outs 44 arcsec wide)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ combined table
def collect(out_dir: Path) -> int:
    """One line per run, then all measured positions of known objects pooled (runs with a spoiled pointing
    are listed but not pooled, since they re-measure the same pictures)."""
    runs = sorted(p.parent for p in out_dir.glob("*/summary.json"))
    if not runs:
        print(f"no runs in {out_dir}")
        return 1
    pooled = []
    print("run".ljust(24), "pics".rjust(4), "solved".rjust(6), 'rms"'.rjust(5), "target found".rjust(13),
          'err"'.rjust(6), "other known found".rjust(17), "unexplained".rjust(11))
    for run in runs:
        s = json.loads((run / "summary.json").read_text())
        sols = [p for p in s["plate_solutions"] if p.get("solved")]
        objs = s["known_objects"]
        tgt = next((o for o in objs if o["object"].split()[0].strip("()") == str(s["target"])), None)
        others = [o for o in objs if o is not tgt]
        tfound = f"{tgt['detections']}/{tgt['in_pictures']}" if tgt and tgt["found"] else "MISSED"
        terr = f"{tgt['mean_error_arcsec']:.3f}" if tgt and tgt["found"] else "-"
        ofound = f"{sum(o['found'] for o in others)}/{len(others)}"
        print(f"{run.name:24s} {s['pictures']:4d} {len(sols):6d} {np.mean([p['rms_arcsec'] for p in sols]):5.3f} "
              f"{tfound:>13s} {terr:>6s} {ofound:>17s} {len(s['unexplained_tracks']):11d}")
        comp = run / "comparison.csv"
        if not s.get("pointing_error_arcsec") and comp.exists() and comp.stat().st_size > 1:
            c = pd.read_csv(comp)
            if len(c):
                pooled.append(c.assign(run=run.name))
    if pooled:
        c = pd.concat(pooled, ignore_index=True)
        nra, ndec = c["dra_arcsec"] / c["sigma_arcsec"], c["ddec_arcsec"] / c["sigma_arcsec"]
        print(f"\nall measured positions of known objects: {len(c)} in {c['run'].nunique()} runs")
        print(f"  distance from JPL: mean {c['sep_arcsec'].mean():.3f}\", median {c['sep_arcsec'].median():.3f}\", "
              f"95th percentile {c['sep_arcsec'].quantile(0.95):.3f}\", worst {c['sep_arcsec'].max():.3f}\"")
        print(f"  mean offset RA {c['dra_arcsec'].mean():+.3f}\", Dec {c['ddec_arcsec'].mean():+.3f}\"; "
              f"scatter per axis RA {c['dra_arcsec'].std():.3f}\", Dec {c['ddec_arcsec'].std():.3f}\"")
        print(f"  error / stated uncertainty, RMS per axis: RA {np.sqrt((nra ** 2).mean()):.2f}, Dec {np.sqrt((ndec ** 2).mean()):.2f} "
              f"(1.0 = the stated uncertainties are right)")
        bright = c["snr"] >= 50
        for name, sel in (("signal-to-noise >= 50", bright), ("signal-to-noise < 50", ~bright)):
            if sel.any():
                print(f"  {name}: {int(sel.sum())} positions, mean distance {c.loc[sel, 'sep_arcsec'].mean():.3f}\"")
    return 0


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Imaging chain on real ZTF pictures vs JPL")
    ap.add_argument("--target", help="asteroid number or designation")
    ap.add_argument("--night", type=int, help="int(obsjd - 0.5) of the night")
    ap.add_argument("--size-arcmin", type=float, default=None, help="cut-out width (default: path + 7 arcmin)")
    ap.add_argument("--max-exposures", type=int, default=8)
    ap.add_argument("--fwhm", type=float, default=2.0, help="seeing guess, arcsec")
    ap.add_argument("--pointing-error", type=float, default=0.0,
                    help="spoil the header pointing by this many arcsec (tests the solver's starting tolerance)")
    ap.add_argument("--vmag-lim", type=float, default=21.0)
    ap.add_argument("--data-dir", default="data/real_imaging")
    ap.add_argument("--out-dir", default="runs/imaging_ztf")
    ap.add_argument("--figure", default=None, help="figure path (default: figure.png in the run folder)")
    ap.add_argument("--collect", action="store_true", help="only print the combined table of all runs in --out-dir")
    args = ap.parse_args()
    if args.collect:
        return collect(Path(args.out_dir))
    if not args.target or args.night is None:
        ap.error("--target and --night are required (or use --collect)")

    tag = f"{args.target.replace(' ', '')}_{args.night}"
    data = Path(args.data_dir) / tag
    out = Path(args.out_dir) / (tag + (f"_pe{int(args.pointing_error)}" if args.pointing_error else ""))
    exp = night_exposures(args.target, args.night, data / "exposures.csv").head(args.max_exposures)
    centre = field_centre(exp)
    cosd = np.cos(np.radians(centre[1]))
    extent = float(np.hypot(np.ptp(exp["ra_obj"]) * cosd, np.ptp(exp["dec_obj"]))) * 60.0
    size = round((args.size_arcmin or max(8.0, extent + 7.0)) * 60.0)
    paths = download_cutouts(exp, centre, size, data)
    if len(paths) < 3:
        raise SystemExit(f"only {len(paths)} pictures downloaded")
    print(f"{args.target}, night {args.night}: {len(paths)} pictures, cut-outs {size / 60:.1f} arcmin, "
          f"{sum(p.stat().st_size for p in paths) / 1e6:.1f} MB in {data}")

    frames = sorted((read_fits(p) for p in paths), key=lambda f: f.jd_start)
    if args.pointing_error:
        for k, f in enumerate(frames):     # same size, different direction per picture
            ang = np.radians(37.0 + 71.0 * k)
            f.ra0, f.dec0 = std_to_radec(args.pointing_error * np.sin(ang), args.pointing_error * np.cos(ang), f.ra0, f.dec0)
            f.ra0, f.dec0 = float(f.ra0), float(f.dec0)
    jds = [f.jd_mid for f in frames]
    radius = max(max(f.data.shape) for f in frames) * ZTF_SCALE / 3600.0 / np.sqrt(2) * 1.1
    cat = catalog.gaia_field(*centre, radius, float(np.mean(jds)), cache=data / "gaia_dr3.csv")
    print(f"Gaia DR3: {len(cat)} reference stars (moved to the date)")

    res = pipeline.process_sequence(frames, cat, pipeline.ImagingConfig(fwhm_arcsec=args.fwhm))
    info = pipeline.write_outputs(res, out, stn=STATION, telescope=ades.ZTF_TELESCOPE)
    from astropy.io import fits

    print("plate solutions (ZTF's own header value in brackets):")
    sol_rows = []
    path_by_name = {p.name: p for p in paths}
    for f, s in zip(frames, res.solutions, strict=True):
        h = fits.getheader(path_by_name[f.name])
        ztf_rms = float(np.hypot(h.get("ASTRRMS1", np.nan), h.get("ASTRRMS2", np.nan)) * 3600 / np.sqrt(2))
        if s is None:
            print(f"  {f.name}: NOT SOLVED")
            sol_rows.append({"picture": f.name, "solved": False})
            continue
        print(f"  {f.band} {f.name[4:18]}: {s.n_stars} stars, residual {s.rms_arcsec:.3f}\" per axis ({ztf_rms:.3f}\"), "
              f"scale {s.scale_arcsec:.4f}\"/px")
        sol_rows.append({"picture": f.name, "solved": True, "stars": s.n_stars, "rms_arcsec": round(s.rms_arcsec, 3),
                         "ztf_header_rms_arcsec": round(ztf_rms, 3), "zero_point": round(s.zero_point, 3)})

    half_width = size / 3600.0 / 2.0
    known = known_objects(centre, half_width, float(np.mean(jds)), args.vmag_lim, data / "known_objects.json")
    objects = {}
    for k in known:
        safe = k["designation"].replace(" ", "_")
        objects[k["name"]] = horizons(k["designation"], jds, data / f"horizons_{safe}.csv")
    comparison, summary, unexplained = score(res, frames, objects)
    comparison.to_csv(out / "comparison.csv", index=False)

    print(f"\nknown asteroids in the field (JPL, V < {args.vmag_lim}): {len(known)}")
    for s in summary:
        if s["found"]:
            print(f"  FOUND {s['object']}: {s['detections']} of {s['in_pictures']} pictures | V {s['v_jpl']} "
                  f"(measured {s['mag_measured']}) | speed {s['rate_measured_deg_day']} deg/day (JPL {s['rate_jpl_deg_day']}) "
                  f"| position vs JPL: mean {s['mean_error_arcsec']}\" max {s['max_error_arcsec']}\" "
                  f"(mean offset RA {s['mean_dra_arcsec']}\", Dec {s['mean_ddec_arcsec']}\")")
        else:
            print(f"  missed {s['object']}: V {s['v_jpl']}, in {s['in_pictures']} pictures; "
                  f"nearest detections {s.get('nearest_detection_arcsec')}")
    print(f"moving objects found: {info['tracklets']}; not a known object: {len(unexplained)} {unexplained}")
    if len(comparison):
        print(comparison[["object", "frame", "band", "dra_arcsec", "ddec_arcsec", "sep_arcsec", "sigma_arcsec", "snr", "mag"]]
              .round(3).to_string(index=False))
    if res.problems:
        print("problems:", res.problems)

    fig_path = Path(args.figure) if args.figure else out / "figure.png"
    draw(fig_path, f"Real ZTF pictures, {args.target}, night {args.night}", frames, res, objects, comparison, unexplained)
    (out / "summary.json").write_text(json.dumps({
        "target": args.target, "night": args.night, "pictures": len(frames), "cutout_arcmin": size / 60,
        "pointing_error_arcsec": args.pointing_error, "reference_stars": len(cat), "plate_solutions": sol_rows,
        "known_objects": summary, "moving_objects_found": info["tracklets"], "unexplained_tracks": unexplained,
        "ades_check": info["ades_problems"], "problems": res.problems, "figure": str(fig_path)}, indent=1))
    print(f"\nresults: {out}  figure: {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
