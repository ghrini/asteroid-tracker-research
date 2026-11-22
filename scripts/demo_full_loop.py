#!/usr/bin/env python3
"""
The whole loop in simulation: point the telescope, take pictures, find the asteroids, write the reports.

A simulated sky with three planted asteroids (known motion) is observed through the safety gate:
dry run, wait for the start time, unpark, slew, sidereal tracking, pictures (each plate-solved against the
star catalogue; the mount's pointing error is measured), back to sidereal, park at the end. The imaging chain
then finds whatever moves and writes measurements.csv and a TEST-only ADES file. Finally the measurements are
compared with where the planted asteroids really were.

Backends:
  --backend sim      the project's simulated telescope with a virtual clock (default; a few seconds; offline)
  --backend omnisim  the ASCOM Alpaca Simulators in real time (start them first; about a minute). Their camera
                     only returns a test pattern, so the pictures are drawn by the sky simulator where the
                     simulated mount really points, with the camera's own exposure timing. The simulated mount is
                     moved to a site where it is night now and put back afterwards.

Usage:
    python scripts/demo_full_loop.py
    python scripts/demo_full_loop.py --backend omnisim
"""
import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.imaging.frames import read_fits
from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene
from asteroid_tracker_agent.imaging.synth import Mover
from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.observing.loop import observe_and_measure
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, offset_to_sky

POINTING_ERROR = (30.0, -25.0)      # arcsec east, north: where the mount really points vs where it thinks


def planted(ra, dec, jd0, fast=False):
    """Three asteroids near the field centre; faster ones for the short real-time sequence."""
    k = 3.0 if fast else 1.0
    return (Mover("A: slow", *offset_to_sky(ra, dec, 70.0, 40.0), jd0, 0.04 * k, 0.01 * k, 18.3),
            Mover("B: medium", *offset_to_sky(ra, dec, -110.0, -60.0), jd0, 0.15 * k, -0.12 * k, 18.0),
            Mover("C: fast", *offset_to_sky(ra, dec, 30.0, -150.0), jd0, -0.30 * k, 0.25 * k, 17.6))


def build_sim(out: Path):
    from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope

    site, jd0 = astro.PALOMAR, SimConfig().start_jd
    ra, dec = (astro.gmst_deg(jd0) + site.lon_deg + 10.0) % 360.0, 30.0
    scene = SkyScene.around(ra, dec, planted(ra, dec, jd0), CameraModel(), seed=3)
    sim = SimulatedTelescope(SimConfig(site=site, scene=scene, image_dir=str(out / "pictures"),
                                       pointing_sigma_arcsec=40.0, seed=2))
    return sim, scene, site, (ra, dec), 30.0, None


def build_omnisim(out: Path, url: str):
    from asteroid_tracker_agent.interfaces import omnisim
    from asteroid_tracker_agent.interfaces.alpaca_telescope import AlpacaTelescope

    if not omnisim.is_running(url):
        raise SystemExit(f"The ASCOM Alpaca Simulators are not answering at {url}. Start them first (see README).")
    jd0 = 2440587.5 + time.time() / 86400.0
    site = omnisim.night_site(jd0)
    if site is None:
        raise SystemExit("No dark site with high sky far from the Moon found right now; try again later.")
    original = omnisim.mount_site(url)
    omnisim.set_mount_site(site, url)
    ra, dec = omnisim.find_target(site, jd0)
    camera = CameraModel()
    scene = SkyScene.around(ra, dec, planted(ra, dec, jd0, fast=True), camera, seed=3)

    def sky(jd_start, exptime_s, pointing_at):     # the mount is perfect in the simulator: add a pointing error
        return scene.render(jd_start, exptime_s, lambda jd: offset_to_sky(*pointing_at(jd), *POINTING_ERROR))

    tel = AlpacaTelescope(url, site=site, poll_s=0.3, filterwheel_no=0, safetymonitor_no=0,
                          filter_map={"r": "Red", "g": "Green", "clear": "Clear"}, image_dir=out / "pictures",
                          pixel_scale_arcsec=camera.scale_arcsec, camera_rotation_deg=camera.rot_deg, image_source=sky)
    res = tel.connect()
    if not res.ok:
        omnisim.set_mount_site(original, url)
        raise SystemExit(f"connect failed: {res.message}")
    return tel, scene, site, (ra, dec), 10.0, lambda: omnisim.set_mount_site(original, url)


def main():
    ap = argparse.ArgumentParser(description="Closed loop in simulation")
    ap.add_argument("--backend", choices=("sim", "omnisim"), default="sim")
    ap.add_argument("--url", default="http://localhost:32323")
    ap.add_argument("--pictures", type=int, default=5)
    ap.add_argument("--out-dir", default="runs/full_loop")
    ap.add_argument("--figure", default=None, help="figure path (default: figure.png in the run folder)")
    args = ap.parse_args()
    out = Path(args.out_dir) / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}_{args.backend}"
    t0 = time.time()
    backend, scene, site, (ra, dec), exptime, restore = (build_sim(out) if args.backend == "sim"
                                                         else build_omnisim(out, args.url))
    try:
        tel = PlateSolvingTelescope(backend, lambda *_: scene.catalog)
        filters = tuple(backend.capabilities["filters"])
        cfg = GuardrailConfig(site=site, allowed_filters=filters, monitor_poll_s=0.5)
        safe = SafeTelescope(tel, cfg)
        req = ObservationRequest("loop-1", "test field", ra, dec, backend.now_jd() + 20.0 / 86400.0, 0.0, 0.0,
                                 tuple(Exposure(exptime, "r") for _ in range(args.pictures)),
                                 position_uncertainty_arcsec=60.0, reason="closed-loop demo")
        print(f"field RA {ra:.3f}, Dec {dec:.3f}; {len(scene.movers)} planted asteroids; backend {args.backend}")
        res = observe_and_measure(safe, req, lambda *_: scene.catalog, out / "results")
        for s in res.report.steps:
            print(f"  - {s}")
        end = safe.end_session()
        print(f"observation: {res.report.status} ({res.report.reason}); park confirmed: {end.park_verified}")
        for d in res.dropped:
            print(f"  dropped {d}")
        for p in res.problems:
            print(f"  problem: {p}")
    finally:
        if restore:
            restore()

    found = {}
    tr = res.sequence.tracklets if res.sequence is not None else []
    print(f"\nmoving objects found: {res.movers} (written to {out / 'results'})")
    for tid, g in (tr.groupby("track_id") if len(tr) else []):
        errs, names = [], []
        for _, r in g.iterrows():
            truth = scene.truth(r.jd_mid)
            d = angular_sep_arcsec(truth.ra.to_numpy(), truth.dec.to_numpy(), r.ra, r.dec)
            names.append(truth.name.iloc[int(np.argmin(d))])
            errs.append(float(np.min(d)))
        name = max(set(names), key=names.count) if min(errs) < 3 else "unexplained"
        found[name] = g
        mv = next((m for m in scene.movers if m.name == name), None)
        speed = f"(true {np.hypot(mv.rate_east, mv.rate_north):.3f})" if mv else ""
        print(f"  {name:12s} {len(g)} pictures | speed {g.rate_arcsec_s.iloc[0]:.3f}\"/s {speed} | "
              f"distance from truth {', '.join(f'{e:.2f}' for e in errs)} arcsec")
    missed = [m.name for m in scene.movers if m.name not in found]
    print(f"  missed: {', '.join(missed) if missed else 'none'}; ADES check: {res.outputs.get('ades_problems') or 'ok'}")
    print(f"total {time.time() - t0:.0f} s")

    if res.pictures:
        f = read_fits(res.pictures[0])
        lo, hi = np.percentile(f.data, [5, 99.7])
        fig, ax = plt.subplots(figsize=(9, 6.8))
        ax.imshow(np.arcsinh(np.clip((f.data - lo) / (hi - lo), 0, None) * 10), cmap="gray", origin="lower")
        colours = ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        for c, (name, g) in zip(colours, found.items(), strict=False):
            ax.plot(g.x, g.y, "o-", color=c, ms=7, mfc="none", lw=1)
            ax.text(g.x.iloc[0] + 12, g.y.iloc[0] + 8, name, color=c, fontsize=10, weight="bold")
        ax.set_title(f"Closed loop ({args.backend}): picture 1 of {len(res.pictures)}, found movers and their paths", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        fig_path = Path(args.figure) if args.figure else out / "figure.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=100)
        print(f"figure: {fig_path}")
    return 0 if res.report.status == "completed" and not missed else 1


if __name__ == "__main__":
    sys.exit(main())
