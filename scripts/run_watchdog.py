#!/usr/bin/env python3
"""
Watchdog for the telescope. Start it in its own window BEFORE the observing program and leave it running.

It parks the mount when the mount is unparked and
  - the observing program crashed, was killed, hung, or stopped checking in;
  - no program has checked in at all (an unparked mount nobody looks after), or the program ended without
    parking;
  - the mount itself is past a limit: a German mount looking east past the meridian (heading for the pier),
    an hour angle outside the allowed range, lower than --min-altitude, or the Sun above --max-sun-alt;
  - the safety monitor (--safetymonitor) has said "unsafe" for --unsafe-grace seconds.
A parked mount needs nothing, so it never acts on one. After acting it stays "tripped": observing programs
that require it refuse to move the mount until it is restarted (look at the telescope first). It never
unparks, slews or disconnects anything. Set the limits to the mount's own settings.

The observing program must use the same heartbeat file:
    hb = Heartbeat("runs/watchdog/heartbeat.json", require_watchdog=True)
    safe = SafeTelescope(telescope, config, heartbeat=hb)

Usage:
    python scripts/run_watchdog.py --url http://localhost:11111 --heartbeat runs/watchdog/heartbeat.json
    python scripts/run_watchdog.py --url http://localhost:32323 --safetymonitor 0 --past-meridian-min 10

Exit code: 0 stopped normally, 2 it had to park the mount. See docs/TELESCOPE_CONNECTION.md, "Watchdog".
"""
import argparse
import signal
import sys
import threading

from asteroid_tracker_agent.guardrails.watchdog import AlpacaWatchdogMount, Watchdog, WatchdogConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Parks the mount when the observing program cannot look after it")
    ap.add_argument("--url", default="http://localhost:11111", help="the mount's Alpaca server")
    ap.add_argument("--telescope", type=int, default=0, help="Alpaca telescope device number")
    ap.add_argument("--safetymonitor", type=int, default=None, help="Alpaca safety monitor device number")
    ap.add_argument("--heartbeat", default="runs/watchdog/heartbeat.json", help="the observing program's heartbeat file")
    ap.add_argument("--status", default=None, help="status file (default: watchdog_status.json next to the heartbeat)")
    ap.add_argument("--log", default=None, help="event log (default: watchdog_log.jsonl next to the heartbeat)")
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between checks")
    ap.add_argument("--grace", type=float, default=15.0, help="seconds after a missed check-in before parking")
    ap.add_argument("--startup-grace", type=float, default=120.0,
                    help="seconds an unparked mount may go without any program checking in")
    ap.add_argument("--unsafe-grace", type=float, default=120.0,
                    help="seconds of 'unsafe' from the safety monitor before parking an unparked mount")
    ap.add_argument("--mount-type", choices=("german", "fork", "altaz"), default="german")
    ap.add_argument("--past-meridian-min", type=float, default=0.0,
                    help="German mount looking east: minutes of time it may track past the meridian")
    ap.add_argument("--hour-angle-min-h", type=float, default=-12.0)
    ap.add_argument("--hour-angle-max-h", type=float, default=12.0)
    ap.add_argument("--min-altitude", type=float, default=5.0, help="degrees")
    ap.add_argument("--max-sun-alt", type=float, default=0.0, help="degrees")
    ap.add_argument("--pier-west-looks-west", action="store_true",
                    help="the mount reports SideOfPier the other way round from the ASCOM definition")
    ap.add_argument("--park-timeout", type=float, default=180.0)
    ap.add_argument("--exit-when-ended", action="store_true",
                    help="stop once the program has ended and the mount is parked")
    ap.add_argument("--on-trip", default=None,
                    help="a command to run once when the watchdog parks the mount (WATCHDOG_REASON is set)")
    ap.add_argument("--max-polls", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    cfg = WatchdogConfig(heartbeat_path=args.heartbeat, status_path=args.status, log_path=args.log,
                         poll_s=args.poll, grace_s=args.grace, startup_grace_s=args.startup_grace,
                         unsafe_grace_s=args.unsafe_grace, mount_type=args.mount_type,
                         past_meridian_deg=args.past_meridian_min / 4.0,
                         hour_angle_min_deg=args.hour_angle_min_h * 15.0,
                         hour_angle_max_deg=args.hour_angle_max_h * 15.0,
                         min_altitude_deg=args.min_altitude, max_sun_alt_deg=args.max_sun_alt,
                         park_timeout_s=args.park_timeout)
    mount = AlpacaWatchdogMount(args.url, args.telescope, args.safetymonitor,
                                pier_west_looks_east=not args.pier_west_looks_west)
    wd = Watchdog(mount, cfg, on_trip=args.on_trip, log=lambda text: print(text, flush=True))

    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    print(f"watchdog: mount at {args.url}, heartbeat {args.heartbeat}, status {cfg.status_file}; "
          f"{args.mount_type} mount, check every {args.poll:g} s", flush=True)
    wd.run(stop, exit_when_ended=args.exit_when_ended, max_polls=args.max_polls)
    return 2 if wd.tripped else 0


if __name__ == "__main__":
    sys.exit(main())
