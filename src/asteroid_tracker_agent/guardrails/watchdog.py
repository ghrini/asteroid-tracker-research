"""Watchdog: a separate process that parks the mount when the observing program can no longer look after it.

Why: the safety gate (`SafeTelescope`) works only while the observing program runs. If the program crashes,
hangs or is killed while the mount is unparked, nothing parks it: a German mount follows the stars into its
pier, and the telescope stays out in rain or daylight.

How it works
- The program writes a heartbeat file (`Heartbeat`): "I am alive, I am doing X, and I will check in again
  within N seconds". `SafeTelescope(heartbeat=...)` beats every second while a command runs, before every
  wait (promising to be back when the wait ends) and after every request (`between_requests_s`).
- The watchdog (`Watchdog`, run by `scripts/run_watchdog.py` in its own process) reads that file and the
  mount every `poll_s` seconds, over its own connection to the mount and with its own copy of the limits.
  It parks the mount when the mount is NOT parked and
    1. the program's process is gone while its heartbeat still says "running" (a crash, or killed);
    2. the program missed its promised check-in by more than `grace_s` (hung, or stuck somewhere slow);
    3. no program has checked in for `startup_grace_s`, or the program ended and left the mount unparked;
    4. the mount itself is past one of its limits (a German mount looking east past `past_meridian_deg`, an
       hour angle outside the allowed range, lower than `min_altitude_deg`), or the Sun is above
       `max_sun_alt_deg`. Read from the mount's own sidereal time, RA, SideOfPier and Altitude, not from the
       program's sums; not while the mount slews; seen on `confirm_polls` polls in a row;
    5. the safety monitor has said "unsafe" for `unsafe_grace_s` (the program parks within seconds while a
       command runs, but it does not watch the weather while it sleeps between requests).
  A parked mount needs nothing, so a slow program, or a long weather wait with the mount parked, never
  trips it.
- Acting means: stop any slew, tracking off, park, and confirm AtPark (retrying). The watchdog is then
  "tripped" until it is restarted: something went wrong and a person should look first. It keeps the mount
  parked meanwhile, and it never unparks, slews or disconnects anything.
- Interlock: with `Heartbeat(require_watchdog=True)` the program refuses to move the mount unless a watchdog
  reports in (status file younger than `watchdog_max_age_s`), watches this heartbeat file, can read the mount
  and has not tripped. Checked at every validation and before every exposure, so the program never runs
  unwatched and stops once the watchdog has acted.

Not covered: the watchdog runs on the same computer as the program, and it reaches the mount only through
the Alpaca server. If the computer, its power or that server dies, it cannot help; the mount's own firmware
limits, and a roof controller that parks the mount before it closes, remain the last line.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

HEARTBEAT_VERSION = 1
GOOD_STATES = ("watching", "waiting", "idle")        # watchdog states in which the program may move the mount


# ------------------------------------------------------------------ small file helpers
def _finite(obj):
    """NaN and infinity become None (JSON has neither)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_finite(v) for v in obj]
    return obj


def write_json_atomic(path: str | Path, data: dict, tries: int = 50) -> bool:
    """Write JSON so that a reader sees the old file or the new one, never half of one. On Windows the
    replace fails while a reader has the file open, so it is retried for up to about half a second.
    Never raises: False when it could not be written."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        text = json.dumps(_finite(data), allow_nan=False, default=str)
    except (TypeError, ValueError):
        return False
    for _ in range(tries):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.01)
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def read_json(path: str | Path, tries: int = 5) -> dict | None:
    """The JSON object in `path`, or None if it is missing, unreadable or not an object."""
    for i in range(tries):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            if i + 1 < tries:
                time.sleep(0.01)
    return None


def same_file(a: str | Path | None, b: str | Path | None) -> bool:
    if not a or not b:
        return False
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _from_meridian(ha_deg: float) -> str:
    """An hour angle in words: '1.2 min (of time) past the meridian' or '0.5 min before the meridian'."""
    minutes = ha_deg * 4.0
    return f"{abs(minutes):.1f} min {'past' if minutes >= 0 else 'before'} the meridian"


def default_status_path(heartbeat_path: str | Path) -> Path:
    return Path(heartbeat_path).with_name("watchdog_status.json")


def process_alive(pid: int) -> bool | None:
    """Whether process `pid` is running (None: cannot tell). Never signals the process: on Windows
    `os.kill(pid, 0)` would terminate it."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = k32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            err = ctypes.get_last_error()
            return True if err == 5 else False if err == 87 else None   # access denied: exists; bad pid: gone
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259                             # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


# ------------------------------------------------------------------ the program's side
@dataclass(frozen=True)
class HeartbeatInfo:
    pid: int
    session: str
    state: str                  # running | ended
    time: float                 # when it was written (unix seconds, the writer's clock)
    deadline: float | None      # the program promised to write again before this (None once ended)
    activity: str
    beat: int

    @staticmethod
    def parse(data: dict | None) -> HeartbeatInfo | None:
        if not data or data.get("version") != HEARTBEAT_VERSION:
            return None
        try:
            info = HeartbeatInfo(int(data["pid"]), str(data["session"]), str(data["state"]), float(data["time"]),
                                 None if data.get("deadline") is None else float(data["deadline"]),
                                 str(data.get("activity", "")), int(data.get("beat", 0)))
        except (KeyError, TypeError, ValueError):
            return None
        if info.state not in ("running", "ended") or not math.isfinite(info.time):
            return None
        if info.state == "running" and (info.deadline is None or not math.isfinite(info.deadline)):
            return None
        return info


class Heartbeat:
    """The observing program's side: says it is alive and when it will check in next, and asks whether a
    watchdog is looking after the mount. Writing never raises: a heartbeat that cannot be written goes
    stale, and the watchdog then parks the mount (fail closed)."""

    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time, timeout_s: float = 60.0,
                 between_requests_s: float = 900.0, require_watchdog: bool = False,
                 watchdog_status: str | Path | None = None, watchdog_max_age_s: float = 30.0):
        """timeout_s: promised check-in while a command runs (the program beats every second then).
        between_requests_s: promised check-in after a request (time to plan the next one).
        require_watchdog: refuse to move the mount unless a watchdog reports in (`watchdog_problem`).
        clock: unix seconds; simulations pass their virtual clock (the watchdog must use the same one)."""
        self.path = Path(path)
        self.status_path = Path(watchdog_status) if watchdog_status else default_status_path(self.path)
        self.clock, self.timeout_s, self.between_requests_s = clock, timeout_s, between_requests_s
        self.require_watchdog, self.watchdog_max_age_s = require_watchdog, watchdog_max_age_s
        self.session = uuid.uuid4().hex[:12]
        self.pid = os.getpid()
        self.beats = 0
        self.write_failures = 0
        self._written: tuple[str, str, float | None] | None = None

    def beat(self, activity: str, within_s: float | None = None) -> bool:
        """I am alive, doing `activity`, and will beat again within `within_s` (default `timeout_s`)."""
        within = self.timeout_s if within_s is None else within_s
        if not math.isfinite(within):
            within = self.between_requests_s
        now = self.clock()
        deadline = now + max(within, 0.0)
        last = self._written
        if last and last[0] == "running" and last[1] == activity and last[2] is not None and \
                abs(last[2] - deadline) < 1.0:
            return True                                     # nothing new to say
        return self._write("running", activity, now, deadline)

    def end(self, activity: str = "program ended") -> bool:
        """The program is stopping on purpose (it parked the mount first)."""
        return self._write("ended", activity, self.clock(), None)

    def _write(self, state: str, activity: str, now: float, deadline: float | None) -> bool:
        self.beats += 1
        data = {"version": HEARTBEAT_VERSION, "pid": self.pid, "session": self.session, "state": state,
                "time": now, "deadline": deadline, "activity": activity[:300], "beat": self.beats}
        ok = write_json_atomic(self.path, data)
        if ok:
            self._written = (state, activity, deadline)
        else:
            self.write_failures += 1
        return ok

    def __enter__(self) -> Self:
        self.beat("started", self.between_requests_s)
        return self

    def __exit__(self, *exc) -> None:
        self.end("program ended" if exc[0] is None else f"program stopped by {exc[0].__name__}")

    def watchdog_status(self) -> dict | None:
        return read_json(self.status_path)

    def watchdog_problem(self) -> str | None:
        """Why the mount must not move now for lack of a watchdog (None: fine, or no watchdog required)."""
        if not self.require_watchdog:
            return None
        st = self.watchdog_status()
        start = f"start one with: python scripts/run_watchdog.py --heartbeat {self.path}"
        if st is None:
            return f"no watchdog is running (no status in {self.status_path}): {start}"
        try:
            age = self.clock() - float(st.get("time"))
        except (TypeError, ValueError):
            return f"the watchdog status in {self.status_path} cannot be read"
        if not age <= self.watchdog_max_age_s:
            return f"the watchdog has not reported for {age:.0f} s (stopped or stuck): {start}"
        if not same_file(st.get("heartbeat"), self.path):
            return f"the watchdog watches {st.get('heartbeat')}, not this program's heartbeat {self.path}"
        state = st.get("state")
        if state == "tripped":
            trip = st.get("tripped") or {}
            return (f"the watchdog parked the mount ({trip.get('reason', '?')}); check the telescope, then "
                    "restart the watchdog")
        if state not in GOOD_STATES:
            return f"the watchdog is {state}: {st.get('note', '')}"
        return None


# ------------------------------------------------------------------ the watchdog's side
@dataclass
class MountReading:
    parked: bool
    slewing: bool
    tracking: bool
    ha_deg: float | None = None          # hour angle (+ west), from the mount's own sidereal time and RA
    dec_deg: float | None = None
    alt_deg: float | None = None
    pointing_state: str | None = None    # German mounts: "east" or "west", the way the telescope looks
    safe: bool | None = None             # safety monitor IsSafe (None: no monitor, or unreadable)
    sun_alt_deg: float | None = None


@dataclass(frozen=True)
class WatchdogConfig:
    heartbeat_path: str
    status_path: str | None = None       # default: watchdog_status.json next to the heartbeat
    log_path: str | None = None          # default: watchdog_log.jsonl next to the heartbeat
    poll_s: float = 2.0
    grace_s: float = 15.0                # a missed check-in is acted on this long after the promised time
    startup_grace_s: float = 120.0       # an unparked mount with no program checking in at all
    unsafe_grace_s: float = 120.0        # safety monitor unsafe this long and the mount still not parked
    mount_type: str = "german"
    past_meridian_deg: float = 0.0       # german, looking east: never tracked further west than this
    hour_angle_min_deg: float = -180.0
    hour_angle_max_deg: float = 180.0
    min_altitude_deg: float = 5.0
    max_sun_alt_deg: float = 0.0
    confirm_polls: int = 2               # a limit must be seen on this many polls in a row
    park_timeout_s: float = 180.0
    repark_every_s: float = 60.0         # while tripped, an unparked mount is parked again this often

    @property
    def status_file(self) -> Path:
        return Path(self.status_path) if self.status_path else default_status_path(self.heartbeat_path)

    @property
    def log_file(self) -> Path:
        return Path(self.log_path) if self.log_path else Path(self.heartbeat_path).with_name("watchdog_log.jsonl")


class Watchdog:
    """One `check()` per poll: read the heartbeat and the mount, decide, park if needed, write the status.

    `mount` needs `read() -> MountReading | None` (None: unreadable) and `park_now(timeout_s) -> (ok, message)`
    (stop, tracking off, park, confirm). `clock` is unix seconds (the same clock the program's heartbeat uses)."""

    def __init__(self, mount, cfg: WatchdogConfig, clock: Callable[[], float] = time.time,
                 alive: Callable[[int], bool | None] = process_alive, log: Callable[[str], None] | None = print,
                 on_trip: str | Callable[[str], None] | None = None):
        self.mount, self.cfg, self.clock, self.alive = mount, cfg, clock, alive
        self.say = log or (lambda text: None)
        self.on_trip = on_trip
        self.hb: HeartbeatInfo | None = None
        self.tripped: dict | None = None
        self.state, self.note = "starting", ""
        self._since: dict[str, float] = {}
        self._limit_polls = 0
        self._last_park_try: float | None = None
        self._said = ""
        self.polls = 0
        self.errors = 0
        self.last_reading: MountReading | None = None

    # -------------------------------------------------------------- decisions
    def _held(self, key: str, condition: bool, now: float, seconds: float) -> float | None:
        """How long `condition` has held (seconds) once it has held for `seconds`; else None."""
        if not condition:
            self._since.pop(key, None)
            return None
        since = self._since.setdefault(key, now)
        return now - since if now - since >= seconds else None

    def _program_reason(self, now: float) -> str | None:
        cfg, hb = self.cfg, self.hb
        if hb is None:
            held = self._held("no_program", True, now, cfg.startup_grace_s)
            return None if held is None else (f"the mount has been unparked for {held:.0f} s and no program has "
                                               f"checked in (no heartbeat in {cfg.heartbeat_path})")
        self._since.pop("no_program", None)
        if hb.state == "ended":
            held = self._held("ended", True, now, cfg.grace_s)
            return None if held is None else (f"the observing program ended ({hb.activity}) but left the mount "
                                               "unparked")
        self._since.pop("ended", None)
        if self.alive(hb.pid) is False:
            return (f"the observing program (process {hb.pid}) has stopped without parking the mount "
                    f"(last activity: {hb.activity}, {now - hb.time:.0f} s ago)")
        if now > hb.deadline + cfg.grace_s:
            return (f"the observing program has not checked in for {now - hb.time:.0f} s although it promised to "
                    f"within {hb.deadline - hb.time:.0f} s (last activity: {hb.activity})")
        return None

    def _limit_problems(self, m: MountReading) -> list[str]:
        cfg, out = self.cfg, []
        if m.slewing:                       # limits apply to a tracking mount; a slew's path is the mount's own
            return out
        if m.ha_deg is not None:
            if cfg.mount_type == "german" and m.pointing_state == "east" and m.ha_deg > cfg.past_meridian_deg:
                out.append(f"it looks east and has followed the stars to {_from_meridian(m.ha_deg)}, beyond its "
                           f"limit of {_from_meridian(cfg.past_meridian_deg)}: heading for the pier")
            if not cfg.hour_angle_min_deg <= m.ha_deg <= cfg.hour_angle_max_deg:
                out.append(f"hour angle {m.ha_deg / 15.0:+.2f} h is outside {cfg.hour_angle_min_deg / 15.0:+.2f} "
                           f"to {cfg.hour_angle_max_deg / 15.0:+.2f} h")
        if m.alt_deg is not None and m.alt_deg < cfg.min_altitude_deg:
            out.append(f"it points {m.alt_deg:.1f} deg above the horizon, below {cfg.min_altitude_deg:.0f} deg")
        if m.sun_alt_deg is not None and m.sun_alt_deg > cfg.max_sun_alt_deg:
            out.append(f"the Sun is {m.sun_alt_deg:.1f} deg high (limit {cfg.max_sun_alt_deg:.0f} deg)")
        return out

    def _reason(self, m: MountReading, now: float) -> str | None:
        problems = self._limit_problems(m)
        self._limit_polls = self._limit_polls + 1 if problems else 0
        if problems and self._limit_polls >= self.cfg.confirm_polls:
            return "the mount is past a limit: " + "; ".join(problems)
        held = self._held("unsafe", m.safe is False, now, self.cfg.unsafe_grace_s)
        if held is not None:
            return f"the safety monitor has said unsafe for {held:.0f} s and the mount is still not parked"
        return self._program_reason(now)

    def _program_state(self, now: float) -> tuple[str, str]:
        hb = self.hb
        if hb is None:
            return "waiting", "no program has checked in yet"
        if hb.state == "ended":
            return "idle", f"the program ended ({hb.activity})"
        if self.alive(hb.pid) is False:
            return "waiting", f"the program (process {hb.pid}) is not running; the mount is parked"
        if now > hb.deadline + self.cfg.grace_s:
            return "waiting", f"the program is late checking in ({now - hb.time:.0f} s); the mount is parked"
        return "watching", f"program {hb.pid}: {hb.activity}"

    # -------------------------------------------------------------- one poll
    def check(self) -> dict:
        now = self.clock()
        self.polls += 1
        info = HeartbeatInfo.parse(read_json(self.cfg.heartbeat_path))
        if info is not None:
            if self.hb is None or info.session != self.hb.session:
                self._event(now, "program", f"following program {info.pid} (session {info.session})")
            self.hb = info                    # an unreadable file keeps the last good heartbeat
        m = self.mount.read()
        self.last_reading = m
        if m is None:
            self._since.clear()
            self._limit_polls = 0
            if self.tripped is None:
                self.state, self.note = "blind", "the mount cannot be read"
        elif self.tripped is not None:
            self.state = "tripped"
            if m.parked:
                self.note = f"mount parked by the watchdog: {self.tripped['reason']}"
            elif self._last_park_try is None or now - self._last_park_try >= self.cfg.repark_every_s:
                self.note = "the mount is unparked again while tripped: parking it again"
                self._park(now, self.note)
        elif m.parked:
            self._since.clear()
            self._limit_polls = 0
            self.state, self.note = self._program_state(now)
        else:
            reason = self._reason(m, now)
            if reason:
                self._trip(now, reason, m)
            else:
                self.state, self.note = self._program_state(now)
                if self.state != "watching":
                    self.note = self.note.replace("; the mount is parked", "") + "; the mount is unparked"
        status = self._write_status(now)
        if self.note != self._said:
            self._said = self.note
            self.say(f"[watchdog {time.strftime('%H:%M:%S', time.gmtime(now))} UTC] {self.state}: {self.note}")
        return status

    def _trip(self, now: float, reason: str, m: MountReading) -> None:
        self.tripped = {"time": now, "reason": reason, "park_ok": None, "park_message": "",
                        "program": asdict(self.hb) if self.hb else None, "mount": asdict(m)}
        self.state, self.note = "tripped", f"PARKING THE MOUNT: {reason}"
        self._write_status(now)                       # the program sees the trip before the park starts
        self.say(f"[watchdog] PARKING THE MOUNT: {reason}")
        self._park(now, reason)
        self._run_hook(reason)

    def _park(self, now: float, why: str) -> None:
        self._last_park_try = now
        try:
            ok, msg = self.mount.park_now(self.cfg.park_timeout_s)
        except Exception as exc:                      # the watchdog itself must keep running
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        if self.tripped is not None:
            self.tripped["park_ok"], self.tripped["park_message"] = bool(ok), msg
        self.note = (f"mount parked by the watchdog: {self.tripped['reason']}" if ok else
                     f"ALARM: park NOT confirmed ({msg}); trying again every {self.cfg.repark_every_s:.0f} s")
        self._event(self.clock(), "park", why, park_ok=bool(ok), message=msg)
        self.say(f"[watchdog] park {'confirmed' if ok else 'NOT CONFIRMED'}: {msg}")

    def _run_hook(self, reason: str) -> None:
        if self.on_trip is None:
            return
        try:
            if callable(self.on_trip):
                self.on_trip(reason)
            else:                                     # an operator-configured command, e.g. a phone alert
                subprocess.Popen(self.on_trip, shell=True, env={**os.environ, "WATCHDOG_REASON": reason})
        except Exception as exc:
            self.say(f"[watchdog] the on-trip alert failed: {type(exc).__name__}: {exc}")

    def _event(self, now: float, kind: str, text: str, **extra) -> None:
        line = {"time": now, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "event": kind,
                "text": text, **extra}
        try:
            self.cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cfg.log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, default=str) + "\n")
        except OSError:
            pass

    def _write_status(self, now: float, state: str | None = None) -> dict:
        m = self.last_reading
        status = {"version": HEARTBEAT_VERSION, "pid": os.getpid(), "time": now, "state": state or self.state,
                  "note": self.note, "heartbeat": os.path.abspath(self.cfg.heartbeat_path),
                  "program": asdict(self.hb) if self.hb else None, "mount": asdict(m) if m else None,
                  "tripped": self.tripped, "polls": self.polls, "errors": self.errors,
                  "limits": {k: getattr(self.cfg, k) for k in ("mount_type", "past_meridian_deg",
                                                               "hour_angle_min_deg", "hour_angle_max_deg",
                                                               "min_altitude_deg", "max_sun_alt_deg")}}
        status = _finite(status)
        write_json_atomic(self.cfg.status_file, status)
        return status

    # -------------------------------------------------------------- the loop
    def run(self, stop: threading.Event | None = None, exit_when_ended: bool = False,
            max_polls: int | None = None) -> None:
        """Poll until `stop` is set (or the program ended with the mount parked, with `exit_when_ended`)."""
        stop = stop or threading.Event()
        self._event(self.clock(), "start", f"watching {self.cfg.heartbeat_path}", config=asdict(self.cfg))
        try:
            while not stop.is_set():
                try:
                    status = self.check()
                except Exception as exc:              # a bug here must not end the watch silently
                    self.errors += 1
                    self.state, self.note = "error", f"{type(exc).__name__}: {exc}"
                    self.say(f"[watchdog] ERROR in a check: {self.note}")
                    status = self._write_status(self.clock())
                if exit_when_ended and status["state"] == "idle" and (status.get("mount") or {}).get("parked"):
                    self.say("[watchdog] the program ended and the mount is parked: stopping")
                    break
                if max_polls is not None and self.polls >= max_polls:
                    break
                stop.wait(self.cfg.poll_s)
        finally:
            if self.tripped is None:
                self.note = "the watchdog has stopped"
                self._write_status(self.clock(), state="stopped")
            self._event(self.clock(), "stop", self.note)


# ------------------------------------------------------------------ the watchdog's own Alpaca connection
class AlpacaWatchdogMount:
    """A minimal, separate Alpaca connection for the watchdog: it reads the mount (and a safety monitor), and
    can only stop, turn tracking off and park. It shares no code with `AlpacaTelescope`, so a fault there does
    not disable it, and it never disconnects a device (that would cut off the observing program)."""

    CLIENT_ID = 4711

    def __init__(self, base_url: str = "http://localhost:11111", telescope_no: int = 0,
                 safetymonitor_no: int | None = None, pier_west_looks_east: bool = True, timeout_s: float = 5.0,
                 poll_s: float = 1.0, session=None):
        import requests

        self.base = base_url.rstrip("/")
        self.t = f"{self.base}/api/v1/telescope/{telescope_no}"
        self.sm = None if safetymonitor_no is None else f"{self.base}/api/v1/safetymonitor/{safetymonitor_no}"
        self.pier_west_looks_east, self.timeout, self.poll_s = pier_west_looks_east, timeout_s, poll_s
        self.http = session or requests.Session()
        self._tid = 0
        self.ready = False
        self.mount_type: str | None = None
        self.frame: int | None = None
        self.site = None
        self.can: dict[str, bool] = {}
        self.last_error = ""

    def _call(self, method: str, url: str, timeout: float | None = None, **fields):
        """(ok, value or message)."""
        self._tid += 1
        ids = {"ClientID": self.CLIENT_ID, "ClientTransactionID": self._tid}
        try:
            if method == "GET":
                r = self.http.get(url, params=ids, timeout=timeout or self.timeout)
            else:
                r = self.http.put(url, data={**ids, **fields}, timeout=timeout or self.timeout)
            r.raise_for_status()
            body = r.json()
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if not isinstance(body, dict):
            return False, "not a JSON object"
        if body.get("ErrorNumber"):
            return False, f"driver error {body.get('ErrorNumber')}: {body.get('ErrorMessage', '')}"
        return True, body.get("Value")

    def _get(self, prop: str, base: str | None = None, kind=None):
        ok, v = self._call("GET", f"{base or self.t}/{prop}")
        if not ok:
            raise LookupError(f"{prop}: {v}")
        if kind is bool and not isinstance(v, bool):
            raise LookupError(f"{prop}: not a boolean ({v!r})")
        if kind is float:
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise LookupError(f"{prop}: not a number ({v!r})") from None
            if not math.isfinite(v):
                raise LookupError(f"{prop}: not finite")
        return v

    def _optional(self, prop: str, base: str | None = None, kind=None):
        try:
            return self._get(prop, base, kind)
        except LookupError:
            return None

    def _setup(self) -> None:
        from asteroid_tracker_agent.utils import astro

        if self._optional("connected", kind=bool) is not True:
            ok, msg = self._call("PUT", f"{self.t}/connected", Connected="true")
            if not ok:
                raise LookupError(f"connect: {msg}")
        if self.sm and self._optional("connected", self.sm, bool) is not True:
            self._call("PUT", f"{self.sm}/connected", Connected="true")
        self.mount_type = {0: "altaz", 1: "fork", 2: "german"}.get(self._optional("alignmentmode"))
        self.frame = self._optional("equatorialsystem")
        lat, lon = self._optional("sitelatitude", kind=float), self._optional("sitelongitude", kind=float)
        self.site = None if lat is None or lon is None else astro.Site("mount", lat, lon, 0.0)
        for key in ("canpark", "cansettracking"):
            self.can[key] = self._optional(key, kind=bool) is True
        self.ready = True

    def read(self) -> MountReading | None:
        from asteroid_tracker_agent.utils import astro

        try:
            if not self.ready:
                self._setup()
            parked = self._get("atpark", kind=bool)
            slewing = self._get("slewing", kind=bool)
            tracking = self._get("tracking", kind=bool)
            ra_h, dec = self._get("rightascension", kind=float), self._get("declination", kind=float)
            lst_h = self._get("siderealtime", kind=float)
        except LookupError as exc:
            self.ready, self.last_error = False, str(exc)       # set up again next time (e.g. after a restart)
            return None
        jd = 2440587.5 + time.time() / 86400.0
        ra = ra_h * 15.0
        if self.frame == 2:                                     # a J2000 mount: RA of date for the hour angle
            ra, _ = astro.precess_j2000_to_date(ra, dec, jd)
        ha = (lst_h * 15.0 - ra + 180.0) % 360.0 - 180.0
        state = None
        if self.mount_type == "german" and not parked:
            side = self._optional("sideofpier")
            if side in (0, 1):
                state = "east" if (side == 1) == self.pier_west_looks_east else "west"
        safe = self._optional("issafe", self.sm, bool) if self.sm else None
        return MountReading(parked, slewing, tracking, ha, dec, self._optional("altitude", kind=float), state, safe,
                            astro.sun_altitude_deg(jd, self.site) if self.site else None)

    def park_now(self, timeout_s: float = 180.0) -> tuple[bool, str]:
        """Stop, tracking off, park; ok only when AtPark confirms it."""
        if not self.ready:
            try:
                self._setup()
            except LookupError as exc:
                return False, f"mount not reachable: {exc}"
        notes = []
        if self._optional("atpark", kind=bool) is True:
            return True, "already parked"
        if self._optional("slewing", kind=bool):
            ok, msg = self._call("PUT", f"{self.t}/abortslew")
            notes.append("slew stopped" if ok else f"abortslew: {msg}")
        if self.can.get("cansettracking", True):
            ok, msg = self._call("PUT", f"{self.t}/tracking", Tracking="false")
            notes.append("tracking off" if ok else f"tracking off: {msg}")
        deadline = time.monotonic() + timeout_s
        for attempt in (1, 2):
            ok, msg = self._call("PUT", f"{self.t}/park", timeout=max(self.timeout, 30.0))
            if not ok:
                notes.append(f"park {attempt}: {msg}")
            end = time.monotonic() + (timeout_s / 2.0 if attempt == 1 else max(deadline - time.monotonic(), 1.0))
            while time.monotonic() < end:
                if self._optional("atpark", kind=bool) is True:
                    return True, "; ".join([*notes, "parked (confirmed by AtPark)"])
                time.sleep(self.poll_s)
        return False, "; ".join([*notes, "AtPark never became true"])
