# Phase 2 report (part 1): the blind baseline pipeline

Date: 2026-10-19 (part 1), 2026-10-20 (part 2, below). Status: candidate selection, within-night linking, two-night linking, a replay/latency harness and an ADES report writer are built; tuned on the tune nights and evaluated once on the held-out test nights (part 1) and test blocks (part 2). Open and optional: catalog known-object matching, an MPC test-endpoint check, a Fink-FAT comparison.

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


---

# Part 2 (2026-10-20): two-night linking, replay latency, ADES writer

## Two-night linking (`pipeline/multinight.py`, `eval/multinight_metrics.py`, `scripts/run_multinight.py`)

**Why:** 22-27% of known candidate alerts belong to objects seen in only one exposure on a night, so no within-night tracklet exists. A tracklet from the other night can reach them by extrapolation.

**Method.** Each night is reduced to objects: a tracklet (fitted velocity) or a single unlinked detection. A tracklet on one night is extrapolated in a straight line (forward from night A, backward from night B) to each object on the other night; the link is accepted if the object is within `tol = tol_base + curv_frac * displacement + n_sigma * sigma_v * dt` of the prediction (`sigma_v` is large for arcs under about 15 minutes); tracklet-to-tracklet links must also have compatible velocities; links are resolved greedily, best first, one per object. Single-to-single links are not attempted (no velocity: the search area would be a degree wide).

**Measured first:** on real asteroids, the straight-line prediction from a one-night tracklet misses by 30" (median), 50" (90%), 70" (99%) one day later, mostly path curvature from Earth's motion, nearly independent of arc length above 15 minutes (shorter arcs: 129" median).

**Metrics (explicit denominators).** *Linkable objects:* known objects with candidate alerts on both nights and at least 2 exposures on one night. A link is *pure* if its known members are one object, *wrong* if two objects or a stationary alert, *unjudged* if one side has no known member. *Coverage:* share of all known candidate alerts in a pure within-night tracklet or a pure link, with and without links.

**Tuning.** A one-at-a-time sweep on the tune blocks (`tune_multinight.py`) showed recall is insensitive to every tolerance (96.5% throughout) while purity is not: tighter tolerances cut wrong links from 807 to 304. The frozen **narrow** setting is tol_base 20", curv_frac 0.05, n_sigma 2, v_tol_frac 0.2. The tight values are tuned on slow main-belt asteroids (little curvature); the **wide** preset keeps the generous defaults, mirroring the within-night presets.

| Preset | Split | Linkable recall | Link purity | Coverage: within-night only -> with links | Wrong links |
|---|---|---|---|---|---|
| narrow | tune (3 blocks) | 96.4% | 99.3% | 73.4% -> 78.7% | 305 |
| narrow | **test (2 blocks, first look)** | **96.1%** | **99.4%** | 77.6% -> **82.1%** | 214 |
| wide | tune | 92.8% | 94.1% | 73.4% -> 78.1% | 2,742 |
| wide | test | 90.7% | 93.0% | 77.5% -> 81.3% | 2,379 |

Linking across nights adds 4.5-5.3 points of coverage. The remaining 18-21% of known alerts are objects seen as single detections on both nights, which this stage cannot reach (both-nights recall: 77-81%). The wide preset's lower purity comes mostly from its wider within-night tracklets contaminating the cross-night step. As in part 1, test matches tune (no sign of overfitting), and the wide preset is the one tuned for purpose rather than purity.

## Replay and latency (`pipeline/replay.py`, `scripts/run_replay.py`)

The archive has no alert publication times, so alerts are assumed to arrive at their exposure time (`--alert-delay` shifts this; real ZTF delays are minutes and add to every number). The pipeline runs every `--update-minutes` of simulated time on everything received so far. Two latencies are separated: **intrinsic** (an object's first to second exposure, set by the survey cadence; a tracklet needs two detections, so no software can beat it) and **after-second** (second exposure to a pure tracklet appearing).

Ten nights, 1-minute updates, narrow preset (range over nights of the per-night median/90th percentile):

| Quantity | Median over nights | Range over nights |
|---|---|---|
| Objects that get a pure tracklet (of those with 2 exposures) | 97% | 95.2-98.2% |
| Intrinsic latency, first to second exposure (median) | 66 min | 56-75 min |
| Intrinsic latency (90th percentile) | 136 min | 110-230 min |
| After-second latency (median) | 0.5 min | 0.5-0.6 min |
| After-second latency (90th percentile) | 0.9 min | 0.9-1.0 min |
| After-second latency (99th percentile) | 67 min | 1-87 min |
| Total, first detection to tracklet (median) | 67 min | 57-77 min |
| Compute per update (99th percentile) | 0.1 s | 0.1-0.2 s |

**Finding: software latency is negligible; the survey cadence dominates.** The pipeline adds about half a minute (with 1-minute updates; about half the update interval in general, 8 minutes at 15-minute updates) on top of a roughly 66-minute wait for the second exposure. The 99th-percentile tail (about an hour) is objects whose first two exposures cannot be linked (too close in time or too small a move), so the tracklet waits for a third detection. An agent layer cannot reduce intrinsic latency; it can only add delay, so its latency cost is a legitimate measured quantity.

## ADES report writer (`pipeline/ades.py`)

Writes the MPC's pipe-separated observation format (ADES PSV, version 2022) for tracklets and checks text against the format rules visible in the IAU ADES repository's examples (header blocks, required columns, `YYYY-MM-DDThh:mm:ss.sssZ` times, angle ranges, 3-character station code, mag requires band). The official sample passes the checker and each kind of corruption is caught (16 tests). **This is a format writer for offline tests; it submits nothing, has not been run against the MPC's own validator or test endpoint,** and uses explicit placeholders where the ZTF alert stream lacks data: astrometric uncertainty (a configurable 0.5"), the reference catalogue (assumed `Gaia2`), and the submitter/observer/measurer names (supplied by the caller). Whether an automated pipeline may be named in the ADES observer fields needs to be checked with the MPC before any real submission.

## What is deliberately not done

- **Catalog known-object matching:** an independent matcher (SkyBoT/MPCORB) is out of scope for the 3-month plan. Real pipelines use the alert producer's cross-match (`ssnamenr`), which here is also the truth label, so it cannot be evaluated by hide-and-seek. The report stage would use it to flag known versus unknown tracklets.
- **Fink-FAT comparison:** needs Fink's alert pipeline and OrbFit, which are not practical on this Windows setup; kept as optional.
- **Orbit fitting:** deferred (see the dependency findings).
- **Real MPC test-endpoint check:** waits for contact details and an observatory-code policy.

## Phase 2 status

Within-night and two-night linking, latency, and a format writer exist; headline numbers on the held-out test split (narrow): 97.6% within-night object recall at 98.3% purity, 96.1% two-night linkable recall at 99.4% purity, 82.1% coverage of known alerts, software latency about half a minute. Known weakness (injection): the narrow preset is blind above 1 deg/day, the wide preset pays 3-6 points of purity for fast-mover recall. Next: Phase 3 (agent layer on top of this baseline, plus the telescope-ready layer); it needs an LLM API key and a verified model ID before any real agent experiment, though the tools, safety checks and simulated telescope can be built and tested with a scripted fake LLM first.
