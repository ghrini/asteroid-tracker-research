# Phase 2 report (part 1): the blind baseline pipeline

Date: 2026-10-19. Status: candidate selection and within-night tracklet linking are built, tuned on the tune nights, and evaluated once on the held-out test nights and on injected synthetic movers. Multi-night linking, the latency harness, the ADES report writer and a Fink-FAT comparison are still open.

## What was built

| Piece | File | Notes |
|---|---|---|
| Blinding | `pipeline/blind.py` | `hide_labels` removes `ssnamenr`, `ssdistnr`, `ssmagnr`, `truth_*`, `syn_*`; `assert_blind` is called by every stage, so a stage cannot read a label |
| Candidates | `pipeline/candidates.py` | positive detection, `ndethist <= 5`, `drb >= 0.5` (rb as fallback) |
| Linker | `pipeline/tracklets.py` | KD-tree pair search, triple test with a lever-arm-scaled tolerance, greedy assembly, greedy one-to-one pairing with a main-belt rate prior; two presets (`narrow`, `wide`) |
| Scoring | `eval/tracklet_metrics.py` | the only code that reads truth; every metric states its denominator |
| Runners | `scripts/run_baseline.py`, `tune_baseline.py`, `run_injection_eval.py` | all save a run record under `runs/` |

85 offline tests pass; the toy-sky tests build movers with known answers (triples, pairs, chains, crossing movers, time-window and speed limits, determinism, "linker never reads labels").

## Definitions (explicit denominators)

- Truth classes: known asteroid (numbered, verified), verified stationary, unlabelled. Unlabelled is never scored as correct or wrong.
- **Findable object-night:** a known object with alerts from at least 2 different exposures among that night's *candidates*.
- **Recovered:** some tracklet containing at least 2 of its candidate alerts is *pure* (all known members one object, no stationary member).
- **Purity:** pure / (pure + wrong) over tracklets that can be judged. Tracklets of only unlabelled alerts (1.2-1.4% of all tracklets) are excluded and reported separately.
- **Alert recall (all known candidates):** share of *all* known candidate alerts that sit in a pure tracklet, including objects seen in only one exposure. This is the honest coverage number: **73-78%**, because 50% of object-nights have a single exposure and cannot be linked within a night.

## How the parameters were set (and what went wrong first)

Measurements on the tune nights fixed the design: known asteroids have short alert histories (99% at most 2 detections) and very high deep-learning real/bogus scores; they move 0.02-0.42 deg/day (median 0.21); repeat detections within a night are 14-175 min apart; a straight line through two detections predicts the third to 0.31" (median) and 1.7" (90%).

First guess (dt 10-240 min, speed up to 1.5 deg/day): 95.7% object recall, 98.3% purity on the tune nights. One night (09-30) was at 85%: **51% of its misses had their repeat exposure 246-288 min later**, beyond the 240-minute window, because that night used a different revisit cadence. A one-at-a-time sweep (`tune_baseline.py`) then showed: `dt_max` 300 min helps recall; a minimum displacement of 2" is a better guard than a minimum time gap (at 2 minutes an asteroid moves 0.6", indistinguishable from noise); a lower speed cap improves purity; the triple tolerance and the real/bogus threshold barely matter. Frozen **narrow** preset: 97.2% recall, 98.9% purity on the tune nights.

## Results (real data, frozen parameters)

| Preset | Split | Object recall | Purity | Alert recall (all known) |
|---|---|---|---|---|
| narrow | tune (6 nights) | 97.2% | 98.9% | 73.4% |
| narrow | **test (4 nights, first look)** | **97.6%** | **98.3%** | 77.6% |
| wide | tune | 97.2% | 95.8% | 73.4% |
| wide | test (second look) | 97.5% | 94.1% | 77.5% |

Test matches tune, so the tuning does not look overfit. The candidate filter keeps 99.1% of known alerts and bounds recall at 99.1%. By brightness (test, narrow) recall falls only from 98.3% to 94.4% across magnitudes 18 to 21. The 95% intervals in `run_baseline.py` resample object-nights as if independent, so they understate the real uncertainty (nights are correlated; with 4 test nights a night-level interval is not meaningful).

## The key finding: tuning on known asteroids hid blindness to fast movers

Injection experiment E2 (fresh random seed, 6,000 synthetic objects, efficiency 0.70; recall of findable synthetic object-nights, i.e. at least 2 candidate alerts from different exposures):

| Injected speed (deg/day) | narrow | wide |
|---|---|---|
| 0.2 (main belt) | 98.7% | 98.7% |
| 1.0 | **57.7%** | 93.4% |
| 3.0 (near-Earth-like) | **0.0%** | 65.7% |

Magnitude barely matters for slow movers (99.1% at 18 down to 97.1% at 20.5). Why the narrow preset fails: its speed cap (1.0 deg/day) was set to maximise purity on *real known asteroids*, which are almost all slow. The real data could never show this; the injection did. (At exactly the cap, half of the 1.0 deg/day objects measure slightly above it, hence 57.7% and not 100%.)

Why even the wide preset reaches only 65.7% at 3 deg/day: **220 of the 222 missed fast objects have only two detections.** With two points and no third to check against, the greedy pairing prefers any nearby pair with a slower, main-belt-like speed over the true fast pair, in dense regions. That is an inherent ambiguity of the speed prior, not a coding error, and a natural place for smarter judgment (magnitude consistency, filter, trailing, real/bogus scores, context).

Cost of the wide preset on real data: 3-4 points of purity (98.9% to 95.8% tune, 98.3% to 94.1% test) with unchanged recall. Which preset is "the baseline" is a research choice: narrow is the best main-belt pipeline; wide is the fair comparison for finding NEO-type movers. **Both are kept and reported.**

## Honest limitations

- The candidate pool is *clean*: of about 35-90k candidates per night, roughly 85% are verified known asteroids and only 1-4% of tracklets are unlabelled-only. A real deployment's pool, with more transients and artefacts, would give lower purity. High purity here partly reflects the pool.
- Stationary rejection is trivially true (stationary alerts are removed by the history rule that also defines their label); it is not evidence of skill and is not reported as such.
- Injection measures linking *given detection*; it says nothing about ZTF's true sensitivity. Its detection model and efficiency factor (0.70) are assumptions calibrated against real known asteroids (see the Phase 1 report).
- The wide preset was chosen after seeing E2 on all nights (including test nights); the final E2 numbers above use a fresh seed, but parameters were not fixed before any exposure to the test split. The narrow preset's test numbers are a clean first look.
- Only within-night linking exists so far. The 22-27% of known alerts from single-exposure objects can only be reached by multi-night linking.

## Implications for the agent comparison

Within-night linking of slow movers is nearly saturated (about 98%), so an agent layer has little to add there. The room for value is in: fast-mover two-point ambiguity, tracklets that cannot be judged (1-4%), multi-night linking, and triage/reporting decisions. Experiments should be framed around those.

## Still open in Phase 2

Multi-night (two-night block) linking; replay harness with per-stage latency (so far only batch timings: linking takes 0.05-0.17 s per night); known-object matching against a catalog (SkyBoT/MPCORB) with an explicit radius and magnitude tolerance; ADES/PSV writer validated against the MPC test endpoint only; a Fink-FAT comparison; the orbit step (deferred).
