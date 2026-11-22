# Telescope connection (ASCOM Alpaca)

Status (2026-11-16): `interfaces/alpaca_telescope.py` rewritten and **tested against the ASCOM Alpaca Simulators**
(OmniSim v0.5.0: telescope interface 4, camera interface 3, filter wheel, safety monitor, dome). Not yet
connected to real hardware. This is road step 2 of `docs/REVIEW_2026-11-16.md` and closes review items H2, H3,
M2 and most of H4.

## What changed

| Review item | Before | Now |
|---|---|---|
| H4: connect | never connected any device | `connect()` connects every configured device and checks it reports Connected; until it succeeds every motion command fails and the status reads as unreadable |
| H3: coordinate frame | J2000 sent to every mount | `EquatorialSystem` read at connect; J2000 used as is, topocentric ("JNow") converted both ways with ERFA (apparent place of date, matches astropy to 0.000"); other frames refused. The difference is about 20 arcmin in 2026 |
| H4: site | Palomar assumed in the backend and the guardrails | the site must be configured (or the mount's adopted explicitly); refused if it differs from the mount's by more than 2 km or 300 m in height; the mount's clock must agree within 5 s |
| new | | the mount's own sidereal time must match its longitude and the clock (catches a stale or wrong longitude or time zone in the mount) |
| new | pointing checked only by RA/Dec readback (same frame, so blind to frame errors) | after every slew the mount's own Altitude/Azimuth are compared with the target's computed here; more than 10 arcmin apart fails the slew |
| H2: park | `park` returned at once; `AtPark` never read | park is ok only when `AtPark` reads true (polled; Park is asynchronous in interface 4), retried once, otherwise "ALARM" |
| H2: abort | `abortslew or abortexposure` (one failure masked by the other) | ok only if the mount confirms it stopped slewing and the camera confirms it stopped exposing; AbortSlew skipped when parked (the driver refuses it with error 1032) |
| H4: capabilities | never checked | CanPark required; rate offsets need CanSetRightAscensionRate/CanSetDeclinationRate; tracking switched on and the sidereal tracking rate selected before offsets or slews |
| H4: filter | ignored but reported as used | selected on the filter wheel and confirmed (our names mapped to the wheel's, e.g. r -> Red), or refused when there is no wheel and a different filter is asked for |
| H4: timing | this computer's clock before the request | the camera's `LastExposureStartTime` and `LastExposureDuration`; flagged when the camera reports whole seconds only |
| H4: picture | never downloaded | downloaded (ImageBytes, JSON fallback; both give identical pixels on the simulator) and saved as FITS with time, filter, site, mount pointing and an optional rough WCS; opens in the imaging chain |
| M2 / C2 | every failure labelled "timeout" (retried); a missing value raised TypeError | only network timeouts and refused connections are "timeout" (retryable); HTTP errors, malformed answers and driver errors (named: 1025 invalid value, 1031 not connected, 1032 parked, 1035 invalid operation, ...) are not; missing values make the status unreadable |
| safety state | always unreadable (so nothing could ever run) | weather from an Alpaca SafetyMonitor (required), roof from a Dome shutter (optional: no dome = no roof), parked from the mount |

## Tested

- 42 offline tests against a stateful fake Alpaca server (`tests/test_alpaca_telescope.py`): every rule above,
  including each refusal at connect, error labels, a park that never completes, an abort that does not stop the
  mount, filters, camera timing, image orientation and the FITS file.
- 8 tests against the running simulators (`tests/test_alpaca_simulator.py`, `pytest --run-sim`), including the
  whole guarded path: `SafeTelescope` validates, dry-runs, waits for the start time, unparks, slews, checks the
  pointing, sets and reads back rates, checks safety and sky before each exposure, takes and saves pictures,
  returns to sidereal tracking, and parks at the end of the session (confirmed by AtPark).
- `scripts/demo_alpaca_sim.py` shows the same run step by step.

Found on the simulator:
- Park really is asynchronous: `AtPark` was still false right after the Park command and true 3 s later. The
  old code would have reported "parked" at once.
- AbortSlew on a parked mount is refused (error 1032), as the review expected.
- After its site was changed, the simulated mount went on using the old longitude for about a second while
  already reporting the new one, and a slew in that window landed 96 deg from the target. The new sidereal-time
  check at connect refuses such a mount.
- The independent altitude/azimuth check agrees with the simulator to about 5 arcsec; re-creating the old frame
  bug on the simulator (treating the JNow mount as J2000) puts the slew about 20 arcmin off, which the check
  catches.
- The simulated camera reports exposure start times to the whole second only, and its picture is a fixed
  8-bit test image, not a star field.

## Mount limits (added 2026-11-22)

A German equatorial mount slewed to a target east of the meridian looks east (tube west of the pier). If it
then follows the target too far past the meridian, the camera or tube can hit the pier or a tripod leg. The
safety layer now knows the mount's limits (`GuardrailConfig`: `mount_type`, `flip_hour_angle_deg`,
`past_meridian_deg`, hour-angle and declination ranges, and a zenith limit for alt-az mounts) and checks them:

| when | what |
|---|---|
| planning (dry run) | the whole sequence, including the slew, stays inside the limits; a German mount looking east does not pass `past_meridian_deg` (default 0: never past the meridian), with a 2-minute margin |
| right after the slew | the pointing state the mount reports (ASCOM `SideOfPier`) must be the one expected from the flip hour angle, else abort and park (a mount whose flip setting differs from the configuration); then the whole remaining sequence is checked with the real state |
| before every exposure | the limits for that exposure |
| after a sequence | the mount is left following the stars only if it stays inside its limits, with its target above `min_tracking_altitude_deg` (10 deg), for `min_safe_tracking_s` (1 hour); otherwise it is parked at once |
| before any wait | `idle_until` and the wait for a later start time park the mount first if it would reach a limit before then |
| connect | `AlignmentMode` gives the mount type; limits configured for another type are refused |

The night runner starts a visit after the meridian flip when the field would otherwise cross the meridian
during the visit (`mount_safe_start`). The simulated mount now has a pier: followed more than 8 deg past the
meridian looking east, it records a collision. Tested in `tests/test_mount_limits.py` (21 tests: without the
gate the simulated mount hits its pier after an hour left tracking; with it, never), `tests/test_night.py`,
and on the ASCOM simulators (`pytest --run-sim`): they report a German mount, and SideOfPier read after
slews 80 minutes east and west of the meridian gives "looking east" and "looking west" as expected, so the
gate's check after the slew passes there.

The defaults suit an unknown German mount. For a real mount, set `past_meridian_deg` and `flip_hour_angle_deg`
from its settings (many mounts allow 5 to 15 minutes past the meridian), and check on the first daylight test
(covers on) which `SideOfPier` value the mount reports east and west of the meridian
(`AlpacaTelescope(pier_west_looks_east=...)`). The mount's own firmware limits must be set as well: they are
the last line if this program stops.

## Watchdog (added 2026-11-22)

The safety gate works only while the observing program runs. If the program crashes, hangs or is killed while
the mount is unparked, nothing parks it, and a German mount then follows the stars into its pier. The watchdog
is a separate process with its own connection to the mount (`guardrails/watchdog.py`,
`scripts/run_watchdog.py`).

- The program writes a heartbeat file: what it is doing and when it will check in next.
  `SafeTelescope(heartbeat=Heartbeat(path, require_watchdog=True))` does this every second while a command runs,
  before every wait (promising to be back when the wait ends), and after every request (`between_requests_s`,
  15 minutes by default, to plan the next one).
- The watchdog reads that file and the mount every 2 seconds. It parks the mount when the mount is **not parked**
  and:

| what | when |
|---|---|
| the program's process is gone while its heartbeat says "running" (crash, killed) | at the next check |
| the program missed its promised check-in (hung, or stuck somewhere slow) | 15 s after the promised time |
| no program has checked in at all, or the program ended and left the mount unparked | after 120 s / 15 s |
| the mount is past a limit while tracking: a German mount looking east past the meridian (heading for the pier), hour angle outside the range, lower than 5 deg, or the Sun above 0 deg | seen on 2 checks in a row, not while slewing |
| the safety monitor has said "unsafe" for 120 s (the program does not watch the weather while it sleeps between requests) | after 120 s |

- The limits are read from the mount itself (its own sidereal time, RA, SideOfPier, Altitude), not from the
  program's sums, and the watchdog has its own copy of the limit settings. It acts only at the limits themselves;
  the program keeps clear of them (2 minutes from the meridian, its target 10 deg above the horizon, the Sun below
  -12 deg), so a correct program never trips it.
- Acting means: stop any slew, tracking off, park, and confirm AtPark (retried; a park that is not confirmed is
  reported as an ALARM and tried again every minute). The watchdog then stays **tripped** until it is restarted:
  something went wrong and a person should look first. It never unparks, slews or disconnects anything.
- Interlock: the program refuses to move the mount unless the watchdog reports in (status file younger than 30 s),
  watches this program's heartbeat file, can read the mount, and has not tripped. This is checked at every
  validation and before every exposure, so the program never runs unwatched, and a night stops once the watchdog
  has acted.
- A parked mount needs nothing: a slow program or a long weather wait with the mount parked never trips it.
- The gate now also parks a mount left following the stars before its target sinks below 10 deg
  (`min_tracking_altitude_deg`); before, a target west of the meridian could be followed down to the horizon.

Run it before the observing program, in its own window, with the mount's real limits:

    python scripts/run_watchdog.py --url http://localhost:11111 --heartbeat runs/watchdog/heartbeat.json --safetymonitor 0 --past-meridian-min 0

Use the same heartbeat path (an absolute path, or the same working folder) in the program. `--on-trip "command"`
runs a command once when it parks the mount (for an alert to a phone). Exit code 2 means it had to park.

Tested in `tests/test_watchdog.py` (38 tests): every rule with a fake mount and clock; the gate's heartbeat and
interlock; a frozen program that left the simulated German mount tracking 38 minutes before the meridian (without
the watchdog it hits its pier about 70 minutes later; with it, the mount is parked 16 minutes after the program's
last check-in); a program that keeps checking in while the mount reaches the meridian (parked by the watchdog's
own limit check); a whole simulated night with the watchdog checking before every heartbeat (no false alarm); and
real processes: a killed and a hung program, and the real `run_watchdog.py` against a small fake Alpaca mount over
HTTP (killed program noticed and the mount parked within the test's 5-second limit).

Checked on the ASCOM simulators with real processes (`scripts/demo_watchdog.py`; run
`runs/watchdog_demo/20261122T182716`). Times to park include the simulator's park slew of about 11 s:

| case | result |
|---|---|
| no watchdog running | the program refused the request; the mount stayed parked |
| program killed during exposure 3, mount tracking | the watchdog acted 0.8 s after the kill; parked (AtPark) 11.5 s after it |
| program hung after a request, mount left tracking (it had promised to check in within 20 s) | acted 25 s after its last check-in; parked at 36 s |
| a program that keeps checking in while the mount it left tracking reaches the meridian looking east (gate bypassed on purpose) | the watchdog's own limit check parked it when the mount reached the limit (50 s after the slew) |

A fault of the simulator, found here: it cannot park a mount that has followed the stars past the meridian while
looking east. Its park stops below the horizon and reports "slewing" for ever (reproduced without the watchdog,
with a plain Park, and after AbortSlew; from before the meridian it parks normally in about 11 s). The last case
therefore runs with the watchdog's limit half a minute before the meridian. On real hardware set the watchdog's
limit at or before the mount's own limit, and on the first daylight test (covers on) check that the mount parks
from there. `pytest --run-sim` includes the crash case.

Not covered: the watchdog runs on the same computer as the program and reaches the mount through the same
Alpaca server. If the computer, its power or that server dies, it cannot help. The mount's firmware limits, and
a roof controller that parks the mount before closing (on a lost heartbeat or bad weather), remain the last line.

## Tracking checked from the pictures (added 2026-11-22)

A mount echoes the rates it was given, so its readback cannot show whether it really moves that way: a driver
whose RA-rate convention is the other way round, a slipping clutch or a stalled motor all pass the readback
check. The plate-solved pictures show it. From the second solved picture of a sequence on, the safety layer
compares how far the picture centre has moved since the first picture with what the commanded rates predict
(`validators.check_tracking`; a constant pointing error cancels). More than 10 arcsec plus 20% of the commanded
motion apart stops the sequence and parks the mount, and the message says what the pictures look like: "as if
the RA rate had the opposite sign", "the sky drifts through the pictures at the sidereal rate" (not tracking),
or the measured rates. A night stops on it, since every later visit would fail the same way. A completed
sequence reports "tracking confirmed from N plate-solved pictures".

- The 10 arcsec leave room for a cheap mount's periodic error. A reversed sign therefore shows once the
  commanded motion over the sequence passes about 6 arcsec (0.05"/s over five 30 s pictures); a slower
  reversal puts the target less than a star image off.
- `AlpacaTelescope(ra_rate_sign=-1)` is the setting for a mount with the other convention (sent and read back
  with the other sign, so the readback check still passes).
- Simulated: two new faults that the readback cannot see, `rate_sign_flipped` and `tracking_stalled`, are
  caught after the third and the second picture; also with simulated pictures that are really plate-solved
  (`tests/test_tracking_check.py`).
- On the ASCOM simulators, through the real Alpaca connection (pictures drawn where the simulated mount says it
  points, then plate-solved): for a target moving 0.5"/s east, six pictures confirm the tracking with the ASCOM
  sign; told to use the opposite sign, the sequence stops with "as if the RA rate had the opposite sign" while the
  rate readback matched (`pytest --run-sim`, 13 of 13 simulator tests pass).
- E4 re-run: every outcome identical; the 228 completed guarded sequences gained the "tracking confirmed" step.

## Still open before real hardware

- The RA-rate sign of the real mount: the first sequence on a moving target over a star field (for example
  0.5"/s) shows "tracking confirmed", or stops with "as if the RA rate had the opposite sign" (then set
  `ra_rate_sign=-1` and run it again). A simulator only shows its own convention.
- A slew-path check (most mounts choose their own path); the mount's firmware limits must be set.
- Hardware-level protection beyond the software watchdog (review C2): the mount's firmware limits, and a roof
  controller that parks and closes when the computer, its power or the network dies.
- Plate solving of a real camera's pictures: `PlateSolvingTelescope` solves every picture (with ASTAP first when
  the mount is more than about 2 arcmin off), so far on simulated pictures; Gaia reference stars for real fields
  still have to be wired into the loop.
- Real site, camera and filter settings (road step 3; the owner's Celestron C8 on an Advanced VX: `docs/MY_TELESCOPE.md`), and a camera whose start times have sub-second precision
  with a synchronised clock (NTP or GPS).
- The official `alpyca` client was not adopted: the hand-written client is now tested against the simulators
  and needs no extra install.
