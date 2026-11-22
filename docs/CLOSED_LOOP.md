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
through the safety gate; bad weather parks the mount and waits (asking again every 10 minutes); the Sun or the
end of the night stops it; the mount is parked at the end. Then **all solved pictures of a field, from every
visit, go through the imaging chain together**. An object seen in two visits is "confirmed", one seen in a
single visit is a "candidate". Outputs: `objects.csv` and `measurements.csv` (for any software), `report.psv`
(ADES, TEST ONLY, confirmed objects), `night_log.jsonl`, `summary.json`.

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

**Supervised mode** (review item M3) is in the safety gate itself: `SafeTelescope(..., approver=...)` asks
before every execution, after a successful dry run, with a plain summary (target, altitude, start time,
exposures, tracking rates). Only an explicit yes lets anything move; an error in the approver counts as no.
`console_approver()` accepts only the word "yes" typed at a terminal and refuses when no person is at a
terminal, so a background run cannot approve itself. `python scripts/demo_night.py --supervised` shows it.

Tests: `tests/test_night.py` (clear night, bad weather, an operator refusing a field: the telescope never
points at it; the main-belt asteroid invisible within a visit but confirmed over two; field choice;
approval rules).

## A bug found on the way: the Moon was in the wrong place

`utils/astro.py` converted the Moon's position to ICRS. ICRS is centred on the solar system's barycentre, and
seen from there the Moon sits next to the Earth, i.e. **opposite the Sun**: every Moon check in the project
(the safety gate's 30 deg rule, the follow-up planner's case file, E4's "near the Moon" scenarios) used the
anti-solar point instead of the Moon. The old test only checked the function against itself. Found because
the field chooser kept avoiding opposition on a night when the real Moon had set. Fixed (geocentric
position), with tests that fail on the old code (the Moon must gain about 12 deg a day on the Sun and match
astropy's geocentric position). Effect on E4: see `docs/PHASE3_AGENTS_REPORT.md`.

## Still open

- The pictures on the ASCOM path are simulated; a real camera (and its timing) is the next real test.
- A blind plate solver (ASTAP or astrometry.net) for pictures whose header pointing is more than about 2
  arcmin off; reference stars from Gaia for real fields (`imaging/catalog.py`) instead of the scene's.
- Tracking at a target's rate (follow-up of fast objects) makes the stars trail; the renderer draws that, but
  the imaging chain expects round stars, so the loop uses sidereal tracking for now.
- Everything listed in `docs/TELESCOPE_CONNECTION.md` (RA-rate sign on the sky, meridian limits, watchdog).

## Reproduce

```bash
python scripts/demo_full_loop.py                      # offline, a few seconds
python scripts/demo_full_loop.py --backend omnisim    # ASCOM simulators running (see README), about 1.5 min
pytest tests/test_closed_loop.py                      # offline loop tests
pytest --run-sim                                      # includes the loop on the ASCOM simulators
```
