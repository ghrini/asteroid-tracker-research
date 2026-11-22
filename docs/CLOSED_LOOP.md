# The closed loop in simulation

Status (2026-11-21): the whole chain runs end to end on simulated hardware: an observation request goes
through the safety gate, the telescope points and tracks, pictures are taken and plate-solved, the imaging
chain finds what moves, and the reports are written. Tested offline (the project's simulated telescope on a
virtual clock) and on the ASCOM Alpaca Simulators in real time. No real hardware yet.

## How it fits together

```
ObservationRequest
  -> SafeTelescope           validate, dry run, wait for the start, unpark, slew, rates, safety + sky checks
  -> PlateSolvingTelescope   every saved picture solved against the reference catalogue (solved flag and
                             measured pointing error are real; unsolved pictures stop the sequence)
  -> backend                 SimulatedTelescope (virtual clock) or AlpacaTelescope (ASCOM, real time)
       pictures              drawn by imaging/scene.py where the mount really points (simulation only:
                             the ASCOM simulator's camera returns a fixed test pattern; pictures are
                             labelled SIMSKY in their header)
  -> observing/loop.py       solved pictures -> imaging chain -> measurements.csv + report.psv (ADES, TEST ONLY)
```

New pieces: `imaging/scene.py` (camera model, sky with planted asteroids, rendering with trails, noise, hot
pixels and cosmic rays; truth and along/cross-track residuals), `imaging/solver.py` (plate-solve one FITS
file from its header pointing; writes the fitted WCS back), `interfaces/solving_telescope.py` (the wrapper),
`observing/loop.py` (`observe_and_measure`), and `scripts/demo_full_loop.py`. The simulated telescope can now
save pictures (its plate-solve fault becomes a cloudy picture); `AlpacaTelescope` takes a simulation-only
`image_source`.

## Results

Three planted asteroids, five pictures, a mount pointing error the system is not told about:

| backend | pictures solved | pointing error measured | asteroids found | distance from truth |
|---|---|---|---|---|
| simulated telescope, virtual clock (30 s exposures) | 5 of 5 | 22" (the simulator's random error) | 3 of 3, all in 5 of 5 pictures | 0.02" to 0.33" |
| ASCOM simulators, real time (10 s exposures, 85 s in all) | 5 of 5 | 39" (30" east, 25" south put in: 39.05") | 3 of 3 | slow 0.06" to 0.17"; medium 0.34" to 0.48"; fast (1.2"/s) up to 1.14" |

On the ASCOM simulators the error grows with speed and lies along the direction of motion: the simulated
camera reports exposure start times in whole seconds, so a fast mover's position is assigned to a time up to
a second too early. The automated test checks exactly that (cross-track errors under 0.5", one clock offset
between 0 and 1.3 s explains the rest). The lesson for a real camera: start times must be precise to a
fraction of a second, from a synchronised clock, or fast objects get wrong positions.

Failure paths tested offline: clouds (unsolved pictures) stop the sequence after two and park; a wrong
reference catalogue leaves every picture unsolved instead of inventing positions; the measured pointing error
matches the simulator's true one within 1".

## Found on the way

- **Slow movers in short sequences were thrown away as stars.** With 4 pictures, a mover going 1.4" per
  picture had a "counterpart" within 1.5" in both neighbouring pictures, so its middle detections were
  marked stationary and the asteroid was lost. A stationary object must now stay put over at least 75% of
  the sequence's time span. Synthetic and real ZTF results are unchanged (all targets found, 0 false movers).
- **Unexplained slew misses on the ASCOM simulator.** In one ten-minute window, three slews ended 6", 36"
  and 59" off in RA (a time-like error: about 0.4 to 4 s of sky rotation). About 50 later slews, including
  the same sequence of park and site changes and slews with the CPU busy, all ended within 2". Not
  explained. Safeguards: after every slew the mount's readback is compared with where it was sent and one
  settling slew is made if they differ by more than 10"; and every picture's real pointing is measured by
  the plate solve.
- The simulator's sidereal time runs a steady 0.7 s behind ours (seen as an 8" to 10" offset in the
  altitude/azimuth check; well inside its 10 arcmin limit).

## A whole night (`observing/night.py`)

`run_night` runs a night on its own: `choose_fields` picks fields on the ecliptic near opposition (high for the
next hours, away from the Moon, at least 5 deg apart); each field is visited twice, at least 30 minutes apart,
through the safety gate; bad weather parks the mount and waits (asking again every 10 minutes); a field about
to cross the meridian is visited after the meridian flip, so a German mount never follows it into the pier
(`docs/TELESCOPE_CONNECTION.md`, "Mount limits"); the Sun or the end of the night stops it; the mount is
parked at the end. Then **all solved pictures of a field, from every
visit, go through the imaging chain together**. An object seen in two visits is "confirmed", one seen in a
single visit is a "candidate". Then every object is checked against the known asteroids (next section).
Outputs: `objects.csv` (with the identification) and `measurements.csv` (for any software), `report.psv`
(ADES, TEST ONLY, confirmed objects, with the number or designation of those identified as known),
`night_log.jsonl`, `summary.json`.

Why measure the visits together: an ordinary main-belt asteroid near opposition moves about 0.25 deg/day,
only about 1.5 arcsec during a 2.5-minute visit (below what the chain accepts as motion) but about 20 arcsec
between visits. In the first version each visit was measured on its own and the visits linked afterwards;
planning the demo showed that would miss most real asteroids, so it was replaced before any result was
reported.

`scripts/demo_night.py` (offline, about a minute): at local midnight at Palomar it chose three fields at
opposition (64 deg up, the Moon set) with 10 planted asteroids (6 main-belt, 3 near-Earth-like, 1 fast):

| | result |
|---|---|
| clear night | all 6 visits completed; **10 of 10** planted asteroids found: 9 confirmed over two visits (all 6 main-belt ones, none of which is visible within one visit), the fast one a single-visit candidate; worst position error per object 0.10" to 0.31" |
| `--weather 25` (weather turns bad after the first round and stays bad) | parked, waited and asked again every 10 minutes until the end of the night; only single-visit candidates (the 3 near-Earth-like objects and the fast one); the main-belt asteroids missed, as expected with one visit |

With the mount limits (2026-11-22) the same demo waits twice for a field to pass the meridian (7 and 3 minutes;
the fields are near opposition, so they transit around midnight) and still finds and identifies all 10.

**Supervised mode** (review item M3) is in the safety gate itself: `SafeTelescope(..., approver=...)` asks
before every execution, after a successful dry run, with a plain summary (target, altitude, start time,
exposures, tracking rates). Only an explicit yes lets anything move; an error in the approver counts as no.
`console_approver()` accepts only the word "yes" typed at a terminal and refuses when no person is at a
terminal, so a background run cannot approve itself. `python scripts/demo_night.py --supervised` shows it.

Tests: `tests/test_night.py` (clear night, bad weather, an operator refusing a field: the telescope never
points at it; the main-belt asteroid invisible within a visit but confirmed over two; field choice;
approval rules; identification of known objects and their numbers in the report).

## Which objects are already known (`observing/known.py`)

Before anything is called new, every object found is compared with the known asteroids at the time of the
measurements. A source of known objects lists those near the measured positions (position, rate, brightness);
each one's position is carried to every measurement time with its rate, and the measured motion is compared
with its rate. Result per object, in `objects.csv`:

| identification | meaning |
|---|---|
| `known` | one known object within 10" of the measured positions, moving the same way (rates agree within 8"/h, 20%, or 3 sigma of the measured rate); its name, `permID` or `provID` are given, and the TEST report carries them |
| `ambiguous` | more than one does |
| `possibly_known` | none within 10", one within 60" moving the same way, and an alignment that close is unlikely by chance (p < 0.05, from how many known objects moving that way are in the searched area): a poorly known orbit, or a wrong match |
| `unknown` | no known object matches. **Not the same as new**: the list stops at a brightness limit, the orbits of recently found objects can be far off, and catalogues lag. The Minor Planet Center decides |
| `unchecked` | no source given, or the source failed (a failed check is never reported as `unknown`) |

Sources: `JplSmallBodyIdent`, NASA JPL's Small-Body Identification service (positions from numerically
integrated orbits as seen from the observatory; one query per field, answers cached on disk), and
`SimulatedKnownObjects` for simulations. The observatory is given by its MPC code or by its coordinates,
which are **rounded to 0.1 deg (about 10 km) before they leave the computer**: enough for the parallax of
asteroids (an error under 0.02" for the main belt, about 1.5" for an object 0.01 au away) without sending
the exact location.

**On real data** (`scripts/eval_known_ztf.py`): the 10 moving objects the imaging chain found in the 9 real
ZTF sequences were identified with JPL's service and compared with the independent assignment of the
evaluation (per-picture JPL Horizons positions):

| case | result |
|---|---|
| the real measurements | **10 of 10 identified correctly** as `known` (7 different numbered asteroids, V 14.5 to 20.0); distance from JPL's predicted positions 0.04" to 0.20"; rates agree to 1"/h |
| control: every time moved by +1 day (the asteroids are then elsewhere) | **0 false identifications** of 10 (all `unknown`); the nearest known objects were 86" to 407" away |
| every position moved 30" (as if the orbit were 30" off) | **10 of 10 `possibly_known` as the right object**; chance of such an alignment 0.4% to 2.3% in these fields |

The control shows why the chance test is needed: in 4 of the 10 controls a known asteroid moving the same
way as the measured object lay 160" to 230" away. At that density a fixed "anything within 2 arcmin moving
the same way" rule would name a wrong object about once in ten tries (a rough estimate from these few fields);
the chance test keeps such alignments out. The evaluation asks JPL 27 times (9 sequences, 3 cases); the
answers are cached.

In the simulated night (`scripts/demo_night.py`) the catalogue holds 8 of the 10 planted asteroids (one of
them with a 40" orbit error); all 10 objects come out right: 7 `known` with their numbers, the poorly known one
`possibly_known`, the 2 uncatalogued ones `unknown`.

Tests: `tests/test_known.py` (JPL's answer format and units, a real answer read to 0.04" of Horizons, the
rounding of the site, caching and failures, every identification rule, one query per field; one live test
against JPL with `--run-live`).

## A bug found on the way: the Moon was in the wrong place

`utils/astro.py` converted the Moon's position to ICRS. ICRS is centred on the solar system's barycentre, and
seen from there the Moon sits next to the Earth, i.e. **opposite the Sun**: every Moon check in the project
(the safety gate's 30 deg rule, the follow-up planner's case file, E4's "near the Moon" scenarios) used the
anti-solar point instead of the Moon. The old test only checked the function against itself. Found because
the field chooser kept avoiding opposition on a night when the real Moon had set. Fixed (geocentric
position), with tests that fail on the old code (the Moon must gain about 12 deg a day on the Sun and match
astropy's geocentric position). Effect on E4: see `docs/PHASE3_AGENTS_REPORT.md`.

## Reports (ADES)

`report.psv` is the MPC's ADES format (pipe-separated), TEST ONLY: station `XXX`, names "TEST ONLY", never sent
anywhere. It carries the telescope block the MPC requires (`ades.Telescope`: design, aperture, detector; the
simulated runs say "simulated", `NightConfig(telescope=ades.celestron_c8(...))` for the owner's C8). The files
from a simulated night and from the real ZTF pictures pass the official IAU validator for submissions. To run it
yourself, install the IAU tools in their own environment (not the project's):

```bash
python -m venv %LOCALAPPDATA%/Programs/IAU-ADES/venv
set SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
%LOCALAPPDATA%/Programs/IAU-ADES/venv/Scripts/python -m pip install <unzipped ADES-Master folder>
%LOCALAPPDATA%/Programs/IAU-ADES/venv/Scripts/python -m ades.psvtoxml report.psv report.xml
%LOCALAPPDATA%/Programs/IAU-ADES/venv/Scripts/python -m ades.valsubmit report.xml        # "submit is OK"
```

`tests/test_ades_official.py` runs these when the tools are installed there (or `ADES_PYTHON` points to them).

## Still open

- The pictures on the ASCOM path are simulated; a real camera (and its timing) is the next real test.
- The known-object check uses the measured positions as they are; it does not fit an orbit, so for a
  near-Earth object observed over hours the straight-line prediction from one epoch can be a few arcsec off
  (inside the 10" match radius for one or two visits). Comets are not searched (asteroids only).
- Reference stars from Gaia for real fields (`imaging/catalog.py`) instead of the scene's, wired into the loop
  (the blind solver, ASTAP, is in place for pointings more than about 2 arcmin off: `docs/IMAGING_REPORT.md`).
- Tracking at a target's rate (follow-up of fast objects) makes the stars trail; the renderer draws that, but
  the imaging chain expects round stars, so the loop uses sidereal tracking for now.
- Everything listed in `docs/TELESCOPE_CONNECTION.md` (the real mount's RA-rate sign, which the pictures now
  check, slew path, firmware limits and a roof controller behind the software watchdog).

## Reproduce

```bash
python scripts/demo_full_loop.py                      # offline, a few seconds
python scripts/demo_full_loop.py --backend omnisim    # ASCOM simulators running (see README), about 1.5 min
pytest tests/test_closed_loop.py                      # offline loop tests
pytest --run-sim                                      # includes the loop on the ASCOM simulators
```
