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

## Still open before real hardware

- The sign of the RA rate offset checked on the sky (bright star or known asteroid); simulators cannot show it.
- Pier side, meridian and hour-angle limits, and a slew-path check; mount firmware limits must be set too.
- An independent watchdog (review C2): a safety monitor or roof controller that parks and closes when this
  program, the computer or the network dies.
- A plate solver for the pictures (they carry only the mount's pointing, so `solved=False` and the safety layer
  stops a sequence after repeated unsolved frames).
- Real site, camera and filter settings (road step 3), and a camera whose start times have sub-second precision
  with a synchronised clock (NTP or GPS).
- The official `alpyca` client was not adopted: the hand-written client is now tested against the simulators
  and needs no extra install.
