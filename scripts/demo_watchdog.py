#!/usr/bin/env python3
"""
The watchdog on the ASCOM Alpaca Simulators: what happens when the observing program dies, hangs, or has a bug.

Every case uses separate processes, as on a real night: the watchdog (`scripts/run_watchdog.py`) in one, the
observing program (this script with --role program: connect, safety gate, heartbeat, one request) in another.
  0. no watchdog running: the program refuses to move the mount at all;
  1. crash: the program is killed in the middle of a sequence (during exposure 3);
  2. hang: the program finishes a request, leaves the mount following the stars, and stops responding;
  3. bug: a program that keeps checking in but leaves the mount tracking just east of the meridian (the safety
     gate is bypassed here on purpose, by commanding the mount directly). The watchdog's own limit check parks
     it. Here the watchdog's limit is set half a minute BEFORE the meridian (--past-meridian-min -0.5): the
     simulator cannot park a mount that has tracked past the meridian looking east (its park stops below the
     horizon and reports "slewing" for ever; reproduced without the watchdog, and after a plain Park).
After each case the time until the mount was parked (AtPark) is measured. The watchdog is restarted between
cases (after a trip it stays tripped until restarted). The simulated mount is moved to a site where it is
night and put back afterwards, and it is left parked.

Usage (start the simulators first):
    python scripts/demo_watchdog.py
    python scripts/demo_watchdog.py --cases crash hang
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.guardrails.watchdog import Heartbeat, read_json
from asteroid_tracker_agent.interfaces import omnisim
from asteroid_tracker_agent.interfaces.alpaca_telescope import AlpacaTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.utils import astro

HERE = Path(__file__).resolve().parent
CASES = ("refuse", "crash", "hang", "bug")


# ------------------------------------------------------------------ the observing program (its own process)
def east_target(site: astro.Site, jd: float) -> tuple[float, float]:
    """A high target 1 to 2 hours east of the meridian, away from the Moon."""
    for ha in (-20.0, -25.0, -15.0, -30.0):
        for ddec in (0.0, 15.0, -15.0, 25.0):
            dec = max(-80.0, min(80.0, site.lat_deg + ddec))
            ra = (astro.gmst_deg(jd) + site.lon_deg - ha) % 360.0
            for _ in range(3):
                ra = (ra + astro.hour_angle_deg(ra, dec, jd, site) - ha) % 360.0
            if astro.altitude_deg(ra, dec, jd, site) > 45.0 and astro.moon_separation_deg(ra, dec, jd) > 35.0:
                return ra, dec
    raise SystemExit("no suitable target east of the meridian right now")


def connect(url: str, site: astro.Site):
    tel = AlpacaTelescope(url, site=site, poll_s=0.3, filterwheel_no=0, safetymonitor_no=0,
                          filter_map={"r": "Red", "g": "Green", "clear": "Clear"})
    res = tel.connect()
    if not res.ok:
        raise SystemExit(f"connect failed: {res.message}")
    return tel


def program(args) -> int:
    site = astro.Site("night test site", args.lat, args.lon, args.alt)
    tel = connect(args.url, site)
    cfg = GuardrailConfig(site=site, allowed_filters=tel.capabilities["filters"], monitor_poll_s=0.5,
                          max_consecutive_solve_failures=args.exposures + 1,     # no plate solver on a test pattern
                          min_safe_tracking_s=600.0)
    hb = Heartbeat(args.heartbeat, require_watchdog=True, between_requests_s=args.between)
    safe = SafeTelescope(tel, cfg, heartbeat=hb)
    jd = tel.now_jd()
    ra, dec = east_target(site, jd)
    req = ObservationRequest("watchdog-demo", "pretend asteroid", ra, dec, jd + 5 / 86400.0, 0.0, 0.0,
                             tuple(Exposure(args.seconds, "r") for _ in range(args.exposures)),
                             position_uncertainty_arcsec=30.0, reason="watchdog demo")
    rep = safe.submit(req)
    print(f"program: dry run {rep.status} {rep.reason}", flush=True)
    if rep.status != "dry_run_ok":
        return 3
    rep = safe.submit(req, dry_run=False)
    print(f"program: request {rep.status} ({rep.reason})", flush=True)
    for step in rep.steps:
        print(f"program:   - {step}", flush=True)
    if args.after == "hang":
        print("program: now hanging (no more check-ins), the mount left following the stars", flush=True)
        time.sleep(3600)
    safe.end_session()
    hb.end()
    return 0


# ------------------------------------------------------------------ the demonstration (parent process)
class Mount:
    """Direct access to the simulated mount, for watching it and for case 3 (the gate bypassed on purpose)."""

    def __init__(self, url: str):
        self.t = f"{url.rstrip('/')}/api/v1/telescope/0"

    def get(self, prop: str):
        body = requests.get(f"{self.t}/{prop}", params={"ClientID": 9, "ClientTransactionID": 1}, timeout=10).json()
        if body.get("ErrorNumber"):
            raise RuntimeError(f"{prop}: {body.get('ErrorMessage')}")
        return body["Value"]

    def put(self, prop: str, **fields):
        body = requests.put(f"{self.t}/{prop}", data={"ClientID": 9, "ClientTransactionID": 1, **fields},
                            timeout=30).json()
        if body.get("ErrorNumber"):
            raise RuntimeError(f"{prop}: {body.get('ErrorMessage')}")

    def park(self, timeout_s: float = 60.0) -> bool:
        if not self.get("atpark"):
            self.put("park")
        return self.wait_parked(timeout_s) is not None

    def wait_parked(self, timeout_s: float) -> float | None:
        end = time.time() + timeout_s
        while time.time() < end:
            if self.get("atpark"):
                return time.time()
            time.sleep(0.2)
        return None


def wait_for(cond, timeout_s: float):
    end = time.time() + timeout_s
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.1)
    return None


def start_watchdog(url: str, folder: Path, poll: float, *extra: str) -> subprocess.Popen:
    log = (folder / "watchdog_output.txt").open("w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, str(HERE / "run_watchdog.py"), "--url", url, "--safetymonitor", "0",
                          "--heartbeat", str(folder / "heartbeat.json"), "--poll", str(poll), "--grace", "5", *extra],
                         stdout=log, stderr=subprocess.STDOUT)
    if not wait_for(lambda: (read_json(folder / "watchdog_status.json") or {}).get("state") in ("waiting", "watching"),
                    30):
        raise RuntimeError("the watchdog did not start")
    return p


def start_program(args, site: astro.Site, folder: Path, after: str, between: float) -> subprocess.Popen:
    log = (folder / "program_output.txt").open("w", encoding="utf-8")
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--role", "program", "--url", args.url,
                             "--lat", str(site.lat_deg), "--lon", str(site.lon_deg), "--alt", str(site.alt_m),
                             "--heartbeat", str(folder / "heartbeat.json"), "--exposures", str(args.exposures),
                             "--seconds", str(args.seconds), "--after", after, "--between", str(between)],
                            stdout=log, stderr=subprocess.STDOUT)


def activity(folder: Path) -> str:
    return (read_json(folder / "heartbeat.json") or {}).get("activity", "")


def stop(p: subprocess.Popen | None) -> None:
    if p is not None and p.poll() is None:
        p.kill()
        p.wait(10)


def finish(folder: Path, mount: Mount, t0: float, wd: subprocess.Popen, timeout_s: float) -> dict:
    """Wait for the watchdog to park the mount; what it said."""
    t_parked = mount.wait_parked(timeout_s)
    st = wait_for(lambda: (s := read_json(folder / "watchdog_status.json")) and s.get("tripped") and
                  s["tripped"].get("park_ok") is not None and s, 10) or {}
    stop(wd)
    trip = st.get("tripped") or {}
    return {"parked": t_parked is not None,
            "seconds_to_park": None if t_parked is None else round(t_parked - t0, 1),
            "seconds_to_decide": None if not trip else round(trip["time"] - t0, 1),
            "watchdog_reason": trip.get("reason"), "park_confirmed": trip.get("park_ok")}


def case_refuse(args, site, folder, mount):
    tel = connect(args.url, site)
    hb = Heartbeat(folder / "heartbeat.json", require_watchdog=True)
    safe = SafeTelescope(tel, GuardrailConfig(site=site, allowed_filters=tel.capabilities["filters"]), heartbeat=hb)
    ra, dec = east_target(site, tel.now_jd())
    rep = safe.submit(ObservationRequest("no-watchdog", "x", ra, dec, tel.now_jd() + 30 / 86400.0))
    return {"status": rep.status, "reason": rep.reason, "mount_still_parked": bool(mount.get("atpark"))}


def case_crash(args, site, folder, mount):
    wd = start_watchdog(args.url, folder, args.poll)
    p = start_program(args, site, folder, "none", 900.0)
    try:
        if not wait_for(lambda: activity(folder).startswith("exposure 3"), 120):
            raise RuntimeError(f"the program never reached exposure 3 (last activity: {activity(folder)!r})")
        tracking = bool(mount.get("tracking")) and not mount.get("atpark")
        t0 = time.time()
        p.kill()                                            # the crash
        p.wait(10)
        return {"killed_during": activity(folder), "mount_tracking_when_killed": tracking,
                **finish(folder, mount, t0, wd, 60)}
    finally:
        stop(p)
        stop(wd)


def case_hang(args, site, folder, mount):
    wd = start_watchdog(args.url, folder, args.poll)
    p = start_program(args, site, folder, "hang", args.between)
    try:
        if not wait_for(lambda: activity(folder).startswith("between requests"), 180):
            raise RuntimeError(f"the request did not finish (last activity: {activity(folder)!r})")
        hb = read_json(folder / "heartbeat.json")
        tracking = bool(mount.get("tracking")) and not mount.get("atpark")
        res = finish(folder, mount, hb["time"], wd, args.between + 60)
        return {"left_tracking_after_the_request": tracking, "promised_check_in_s": args.between,
                "seconds_after_last_check_in": res.pop("seconds_to_park"), **res}
    finally:
        stop(p)
        stop(wd)


def case_bug(args, site, folder, mount):
    """A program that keeps saying all is well while the mount tracks across the meridian looking east."""
    wd = start_watchdog(args.url, folder, args.poll, "--past-meridian-min", str(args.limit_min))
    hb = Heartbeat(folder / "heartbeat.json")
    done = threading.Event()

    def keep_checking_in():
        while not done.is_set():
            hb.beat("busy (a bug: never parks the mount)", 60.0)
            done.wait(1.0)

    beat = threading.Thread(target=keep_checking_in, daemon=True)
    beat.start()
    try:
        mount.put("connected", Connected="true")
        if mount.get("atpark"):
            mount.put("unpark")
        mount.put("tracking", Tracking="true")
        lst_h, dec = float(mount.get("siderealtime")), max(-80.0, min(80.0, site.lat_deg - 10.0))
        ra_h = (lst_h + args.minutes_east / 60.0) % 24.0      # in the mount's own frame: hour angle = LST - RA
        mount.put("slewtocoordinatesasync", RightAscension=str(ra_h), Declination=str(dec))
        wait_for(lambda: not mount.get("slewing"), 120)
        side = mount.get("sideofpier")
        ha_min = ((float(mount.get("siderealtime")) - float(mount.get("rightascension")) + 12.0) % 24.0 - 12.0) * 60.0
        t0 = time.time()
        res = finish(folder, mount, t0, wd, args.minutes_east * 60.0 + 90.0)
        return {"side_of_pier_after_slew": {0: "pierEast (looking west)", 1: "pierWest (looking east)"}.get(side, side),
                "minutes_before_the_meridian": round(-ha_min, 2), "watchdog_limit_min": args.limit_min,
                "seconds_to_park_after_the_slew": res.pop("seconds_to_park"), **res}
    finally:
        done.set()
        beat.join(5)
        hb.end("demo case finished")
        stop(wd)


def main() -> int:
    ap = argparse.ArgumentParser(description="The watchdog on the ASCOM Alpaca Simulators")
    ap.add_argument("--url", default=omnisim.DEFAULT_URL)
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--exposures", type=int, default=6)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--between", type=float, default=20.0, help="hang case: the promised check-in (s)")
    ap.add_argument("--minutes-east", type=float, default=1.5, help="bug case: how far east of the meridian")
    ap.add_argument("--limit-min", type=float, default=-0.5,
                    help="bug case: the watchdog's limit, minutes of time past the meridian (negative: before it)")
    ap.add_argument("--poll", type=float, default=1.0, help="the watchdog's check interval (s)")
    ap.add_argument("--out-dir", default="runs/watchdog_demo")
    ap.add_argument("--role", choices=("demo", "program"), default="demo", help=argparse.SUPPRESS)
    ap.add_argument("--lat", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--lon", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--alt", type=float, help=argparse.SUPPRESS)
    ap.add_argument("--heartbeat", help=argparse.SUPPRESS)
    ap.add_argument("--after", choices=("none", "hang"), default="none", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.role == "program":
        return program(args)

    if not omnisim.is_running(args.url):
        print(f"The ASCOM Alpaca Simulators are not answering at {args.url}. Start them first (see README).")
        return 1
    site = omnisim.night_site(2440587.5 + time.time() / 86400.0)
    if site is None:
        print("No dark site with high sky far from the Moon found right now; try again later.")
        return 1
    out = Path(args.out_dir) / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    original, mount, results = omnisim.mount_site(args.url), Mount(args.url), {}
    try:
        omnisim.set_mount_site(site, args.url)
        for name in args.cases:
            folder = out / name
            folder.mkdir(parents=True, exist_ok=True)
            mount.park()
            print(f"--- {name}", flush=True)
            try:
                results[name] = globals()[f"case_{name}"](args, site, folder, mount)
            except Exception as exc:
                results[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(results[name], indent=1), flush=True)
    finally:
        parked = mount.park()
        if not parked:                                       # a stuck park: stop the slew and try once more
            mount.put("abortslew")
            parked = mount.park()
        omnisim.set_mount_site(original, args.url)
        results["mount_parked_at_the_end"] = parked
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"summary: {out / 'summary.json'}; the simulated mount is parked: {parked}; its own site is back")
    ok = all(r.get("parked") for k, r in results.items() if k in ("crash", "hang", "bug")) and \
        results.get("refuse", {}).get("status", "rejected") == "rejected"
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
