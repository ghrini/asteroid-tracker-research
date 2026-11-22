#!/usr/bin/env python3
"""
Watch the safety-gated telescope drive the ASCOM Alpaca Simulators (simulated mount, camera, filter wheel and
safety monitor; no real hardware).

Start the simulators first (see README, "Telescope simulator"), then open http://localhost:32323 and click
"Telescope" to watch the mount move while this runs. The simulated mount is moved to a site where it is
night right now (the safety rules only allow observing in the dark) and its own site is put back at the end.

What happens:
1. connect: frame, site, clock and capabilities are checked before anything moves;
2. a request for a target below the horizon is refused by the gate (nothing moves);
3. a real request: dry run, wait for the start time, unpark, slew (pointing checked against the mount's own
   altitude/azimuth), tracking rates set and read back, 3 pictures (safety and sky checked before each,
   saved as FITS), back to sidereal tracking;
4. end of session: park, confirmed by the mount.

Usage:
    python scripts/demo_alpaca_sim.py [--exposures 3] [--seconds 2]
"""
import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.interfaces import omnisim
from asteroid_tracker_agent.interfaces.alpaca_telescope import AlpacaTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.utils import astro


def say(t0, text):
    print(f"[{time.time() - t0:6.1f} s] {text}")


def main():
    ap = argparse.ArgumentParser(description="Safety-gated telescope on the ASCOM Alpaca Simulators")
    ap.add_argument("--url", default=omnisim.DEFAULT_URL)
    ap.add_argument("--exposures", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--out-dir", default="runs/alpaca_sim_demo")
    args = ap.parse_args()
    if not omnisim.is_running(args.url):
        print(f"The ASCOM Alpaca Simulators are not answering at {args.url}. Start them first (see README).")
        return 1
    t0 = time.time()
    original = omnisim.mount_site(args.url)
    site = omnisim.night_site(2440587.5 + time.time() / 86400.0)
    if site is None:
        print("No dark site with high sky far from the Moon found right now; try again later.")
        return 1
    out = Path(args.out_dir) / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    try:
        say(t0, f"moving the simulated mount to a site where it is night now: lat {site.lat_deg}, lon {site.lon_deg}")
        omnisim.set_mount_site(site, args.url)
        tel = AlpacaTelescope(args.url, site=site, poll_s=0.3, filterwheel_no=0, safetymonitor_no=0,
                              filter_map={"r": "Red", "g": "Green", "clear": "Clear"}, image_dir=out,
                              pixel_scale_arcsec=1.5)
        res = tel.connect()
        say(t0, f"connect: {res.message}")
        if not res.ok:
            return 1
        cfg = GuardrailConfig(site=site, allowed_filters=tel.capabilities["filters"], monitor_poll_s=0.5,
                              max_consecutive_solve_failures=args.exposures + 1)   # no plate solver yet
        safe = SafeTelescope(tel, cfg, audit=lambda e: None)
        jd = tel.now_jd()

        # opposite the meridian and mirrored in declination: well below the horizon
        below = ((astro.gmst_deg(jd) + site.lon_deg + 180.0) % 360.0, -site.lat_deg)
        bad = ObservationRequest("demo-below-horizon", "nothing", *below, jd + 30 / 86400.0)
        rep = safe.submit(bad, dry_run=True)
        say(t0, f"request for a target below the horizon: {rep.status.upper()} ({rep.reason})")

        ra, dec = omnisim.find_target(site, jd)
        req = ObservationRequest("demo-1", "pretend asteroid", ra, dec, jd + 15 / 86400.0, 0.01, 0.005,
                                 tuple(Exposure(args.seconds, "r") for _ in range(args.exposures)),
                                 position_uncertainty_arcsec=30.0, reason="simulator demo")
        rep = safe.submit(req, dry_run=True)
        say(t0, f"dry run of a real request (RA {ra:.2f}, Dec {dec:.2f}, moving 0.01\"/s east): {rep.status}")
        say(t0, "executing: watch http://localhost:32323 -> Telescope")
        rep = safe.submit(req, dry_run=False)
        for step in rep.steps:
            print(f"           - {step}")
        say(t0, f"request finished: {rep.status.upper()} ({rep.reason})")
        for e in rep.exposures:
            print(f"           picture: {e.image_path}  ({e.message})")
        end = safe.end_session()
        say(t0, f"end of session: park {'confirmed' if end.park_confirmed else 'NOT confirmed'}; "
                f"mount reports parked: {end.park_verified}")
        return 0 if rep.status == "completed" and end.park_verified else 1
    finally:
        omnisim.set_mount_site(original, args.url)
        say(t0, f"the simulated mount's own site is back (lat {original.lat_deg}, lon {original.lon_deg})")


if __name__ == "__main__":
    sys.exit(main())
