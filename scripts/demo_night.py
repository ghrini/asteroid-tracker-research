#!/usr/bin/env python3
"""
A whole night of automatic asteroid observing, in simulation (offline, virtual clock: about a minute).

At local midnight at Palomar the system chooses fields on the ecliptic near opposition (high, away from the
Moon), visits each twice about 30 minutes apart through the safety gate (every picture plate-solved),
measures each field's pictures from both visits together, says which objects are already known asteroids,
and writes the night's results: objects.csv and measurements.csv for any software, and a TEST-only ADES file
of the confirmed objects. The sky has planted asteroids with known motion, so every reported object is
checked against the truth. The simulation's catalogue of known asteroids holds the main-belt and fast ones
(numbered 900001.., positions 1" off as for good orbits) and one near-Earth-like object with a poor orbit
(40" off); the other near-Earth-like objects are not in it.

Options:
  --supervised      ask at the keyboard before every observation (type yes); anything else skips it
  --weather N       the weather turns bad at the Nth telescope command and stays bad: watch the system park
                    and wait until the night runs out

Usage:
    python scripts/demo_night.py
    python scripts/demo_night.py --supervised
    python scripts/demo_night.py --weather 25
"""
import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from asteroid_tracker_agent.guardrails.approval import console_approver
from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.imaging.scene import CameraModel, SkyAtlas, SkyScene
from asteroid_tracker_agent.imaging.synth import Mover
from asteroid_tracker_agent.interfaces.sim_telescope import Fault, SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
from asteroid_tracker_agent.observing.known import SimulatedKnownObjects
from asteroid_tracker_agent.observing.night import NightConfig, choose_fields, run_night
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import offset_to_sky


def plant(field, k, jd):
    """Asteroids typical near opposition: main-belt ones drifting west about 0.25 deg/day, one faster
    near-Earth-like object per field, and one fast object that leaves the picture before the revisit."""
    movers = (Mover(f"{field.name}-mainbelt-1", *offset_to_sky(field.ra_deg, field.dec_deg, 120.0, 90.0), jd,
                    -0.0104, -0.003, 18.4),
              Mover(f"{field.name}-mainbelt-2", *offset_to_sky(field.ra_deg, field.dec_deg, -200.0, -60.0), jd,
                    -0.0090, 0.002, 18.9),
              Mover(f"{field.name}-neo", *offset_to_sky(field.ra_deg, field.dec_deg, 150.0, -140.0), jd,
                    -0.06, 0.03, 18.0))
    if k == 0:
        movers += (Mover(f"{field.name}-fast", *offset_to_sky(field.ra_deg, field.dec_deg, 0.0, -250.0), jd,
                         0.10, 0.45, 17.5),)
    return movers


def main():
    ap = argparse.ArgumentParser(description="A simulated night of automatic asteroid observing")
    ap.add_argument("--fields", type=int, default=3)
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--weather", type=int, default=None, help="weather turns bad at this telescope command")
    ap.add_argument("--out-dir", default="runs/night")
    args = ap.parse_args()

    site = astro.PALOMAR
    jd0 = SimConfig().start_jd + 4.6 / 24.0                  # local midnight at Palomar
    fields = choose_fields(site, jd0, n=args.fields)
    if not fields:
        print("no suitable fields at this time")
        return 1
    print(f"fields chosen near opposition: {', '.join(f'{f.name} (RA {f.ra_deg:.2f}, Dec {f.dec_deg:+.2f})' for f in fields)}")
    sky = SkyAtlas([SkyScene.around(f.ra_deg, f.dec_deg, plant(f, k, jd0), CameraModel(), seed=20 + k)
                    for k, f in enumerate(fields)])
    print(f"planted asteroids: {len(sky.movers)}")
    names = [m.name for m in sky.movers]
    poor = [n for n in names if n == "F2-neo"]               # in the catalogue, but with a poor orbit
    known = SimulatedKnownObjects(sky.movers, known={n for n in names if "-neo" not in n} | set(poor),
                                  orbit_error_arcsec={n: 40.0 for n in poor}, default_error_arcsec=1.0,
                                  numbered_from=900001)
    out = Path(args.out_dir) / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    faults = (Fault("weather_trip", args.weather),) if args.weather else ()
    sim = SimulatedTelescope(SimConfig(site=site, start_jd=jd0, scene=sky, image_dir=str(out / "pictures"),
                                       pointing_sigma_arcsec=40.0, seed=7, faults=faults))
    safe = SafeTelescope(PlateSolvingTelescope(sim, sky.catalog_for), GuardrailConfig(site=site),
                         approver=console_approver() if args.supervised else None)
    t = time.time()
    res = run_night(safe, fields, sky.catalog_for, out, NightConfig(), night_end_jd=jd0 + 3.0 / 24.0, log=print,
                    known=known)
    print(f"\n{(sim.now_jd() - jd0) * 24:.2f} simulated hours in {time.time() - t:.0f} s; {res.ended}")

    if res.objects.empty:
        print("no moving objects found")
        return 0
    r = sky.residuals(res.measurements.assign(track_id=res.measurements["object_index"]))
    truth = r.groupby("track_id").agg(name=("name", "first"), worst=("error_arcsec", "max"))
    print("\nobjects (checked against the planted asteroids):")
    right = 0
    for _, o in res.objects.iterrows():
        tr = truth.loc[int(o["object"][1:])] if int(o["object"][1:]) in truth.index else None
        what = f"{tr['name']}, worst {tr['worst']:.2f}\" from truth" if tr is not None else "?"
        ident = o["identification"] + (f" as {o['known_as']} ({o['known_sep_arcsec']:.1f}\")" if o["known_as"] else "")
        print(f"  {o['object']} {o['status']:9s} {o['field']} {o['visits']} visit(s), {o['measurements']:2d} positions, "
              f"{o['rate_deg_per_day']:.3f} deg/day, mag {o['mag']:.1f}  -> {what}; {ident}")
        if tr is not None:
            in_cat = known.known is None or tr["name"] in known.known
            right += (o["known_as"].endswith(f"({tr['name']})") and o["identification"] != "ambiguous") if in_cat \
                else o["identification"] == "unknown"
    print(f"identification right for {right} of {len(res.objects)} objects (a catalogued one named as itself, "
          f"an uncatalogued one 'unknown')")
    found = set(r.name) - {"unexplained"}
    missed = sorted({m.name for m in sky.movers if any(m.name.startswith(f.name) for f in fields)} - found)
    print(f"\nplanted asteroids found: {len(found)} of {len(sky.movers)}; missed: {', '.join(missed) or 'none'}")
    print(f"results: {out / 'objects.csv'}, {out / 'measurements.csv'}, {out / 'report.psv'} (TEST ONLY)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
