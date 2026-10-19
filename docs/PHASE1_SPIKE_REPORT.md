# Phase 1 spike report: one night of ZTF alerts and a verified answer key

Date: 2026-10-19. Goal of the spike: show that one night of public ZTF alerts can be downloaded, parsed, and turned into a *trustworthy* answer key of known asteroids. Result: **yes, for numbered asteroids.**

## What was done

- Downloaded the 2026-10-17 UTC nightly archive (2.11 GB, about 30 s at roughly 70 MB/s; it is the smallest recent night that has data, the 2-11 GB range is typical).
- Parsed it to one Parquet table: **40,723 alerts in 58 s, 4 MB**, 35 columns (image stamps dropped; the tarball stays on disk if stamps are needed).
- Checked the known-object labels against JPL Horizons independently (observer code I41, astrometric RA/Dec).

Code: `src/asteroid_tracker_agent/data/alerts.py` (list, resumable download, parse), `data/truth.py` (Horizons check), `scripts/build_alert_table.py`, `scripts/spot_check_truth.py`. 43 offline tests (45 with live).

## The night

| Item | Value |
|---|---|
| Alerts / distinct objectIds | 40,723 / 35,240 |
| Time span | **only 2.8 hours** (02:31-05:18 UT); a short night, so not representative; use full nights for the real replay |
| Fields / filters | 38 fields; r 19,608, g 12,757, i 8,358 |
| Alerts with a known asteroid name nearby (`ssnamenr`) | 5,454 (13.4%), 4,496 distinct objects |
| Of those, within 5" (positive detections) | 5,400 alerts, 4,454 objects |
| Objects with more than one alert tonight | 4,835 |
| Alerts with no known object nearby but drb > 0.9 and at most 3 detections | 153 (**not** verified to be moving; only a pool worth examining later) |

## Findings that change the plan

1. **`ssdistnr` is rounded to whole arcseconds** (0 means under 0.5", 1 means 0.5-1.5"). Our independent separations agree (0": median 0.18", 1": median 0.52"). 99% of labelled alerts are 0 or 1; values like 13-28 are "nearest object is far", not matches.
2. **Numbered asteroids verify very well.** 50 randomly sampled objects (one alert each, seed 0): **50/50 lookups succeeded; median separation from the JPL position 0.24", 90th percentile 0.51", maximum 0.65"**. Magnitudes are consistent (alert PSF magnitude minus JPL V is about -0.27 in r and -0.45 in i, the expected colour offset; ZTF's own predicted magnitude shows the same offset).
3. **Provisional designations do not verify reliably.** 99.7% of labels are numbered; the rest are packed provisional names like `2017DB37`. All 18 distinct ones were checked (Horizons needs `2017 DB37`; normalisation added): 12 of 18 within 5", but three that ZTF lists within 1.5" were 7.5", 51.7" and 94,515" (26 degrees, probably a different object) from JPL's position, because short-arc orbits are uncertain and catalogues differ. **Decision: the answer key uses numbered asteroids only** (`numbered_only=True` by default; the flag `--include-provisional` overrides it).
4. **What this validates and what it does not.** It validates *precision*: when ZTF says object X is at a detection, X really is there to sub-arcsecond. It does **not** validate *completeness*: known asteroids that were in the field but produced no alert are invisible to this check. The completeness denominator (the "findable set") still has to be built from predicted positions, which is the next Phase 1 task.
5. Small gotchas fixed along the way: packed designations need a space for Horizons; astrometric (not apparent) coordinates are the right comparison frame; `.gitignore`'s `data/` rule was also hiding the new `src/.../data/` package (now anchored to the repo root).

## Cost of scaling to the planned 7-10 nights

At the measured rates, 10 full nights is roughly 60-90 GB of downloads (about 20-25 minutes at 70 MB/s), about 10 minutes of parsing, and 30-50 MB of Parquet. Disk free is 320 GB. Archive size per night varies from 2 to 11 GB; some nights are empty (74-byte files) and should be skipped.

## Decisions and open questions

- **Decision (made):** answer key = numbered asteroids with `ssdistnr <= 1` (equivalently within 1.5"), positive detections.
- **Open:** which 7-10 nights to use (suggest consecutive full nights, avoiding bright-moon runs, to keep the real-time replay realistic and to get multi-night tracklets); whether to keep non-numbered known objects as a separate "uncertain" class rather than discarding them.
- **Next (Phase 1 remaining tasks):** choose and download the replay window; build the findable-set denominator from predicted positions per exposure (SkyBoT or Horizons, within the ZTF footprints); label contaminants (satellite tracklets, low-drb); define night-based splits; make a small injection set; write the data manifest with checksums.


---

# Update 2026-10-19: replay window built

## The window

10 consecutive full UTC nights, **2026-09-29 to 2026-10-08** (83 GB of tarballs, about 25 minutes to download and 33 minutes to parse). Moon illumination falls from 0.92 to 0.07 across the window. Tables and the manifest are under `data/` (gitignored); rebuild with `scripts/build_alert_table.py --night ...` and `scripts/build_manifest.py`.

| night | split | alerts | exposures | hours | known | known objects | stationary | unlabelled |
|---|---|---|---|---|---|---|---|---|
| 20260929 | tune | 161,075 | 14,331 | 9.4 | 33,955 | 18,775 | 121,093 | 6,027 |
| 20260930 | tune | 167,660 | 14,254 | 10.0 | 35,049 | 21,919 | 126,873 | 5,738 |
| 20261001 | test | 191,666 | 18,251 | 9.6 | 62,275 | 31,280 | 106,880 | 22,511 |
| 20261002 | test | 161,329 | 12,993 | 7.1 | 56,395 | 29,963 | 92,742 | 12,192 |
| 20261003 | tune | 142,273 | 10,510 | 5.7 | 46,079 | 24,451 | 90,151 | 6,043 |
| 20261004 | tune | 137,067 | 9,991 | 5.7 | 41,547 | 26,359 | 88,556 | 6,964 |
| 20261005 | test | 150,289 | 13,311 | 10.2 | 58,479 | 29,542 | 73,284 | 18,526 |
| 20261006 | test | 176,383* | 15,096 | 8.3 | 76,633 | 38,675 | 67,016 | 32,893 |
| 20261007 | tune | 191,008 | 17,080 | 8.7 | 83,208 | 41,695 | 69,635 | 38,165 |
| 20261008 | tune | 232,826 | 19,313 | 10.3 | 87,446 | 44,153 | 107,409 | 37,971 |

Total after de-duplication: **1,711,576 alerts**; known 580,982 (34%), stationary 943,616 (55%), unlabelled 186,978 (11%). The `known`/`stationary`/`unlabelled` columns in the table were computed before the 159-row de-duplication (night 20261006, marked *); the manifest has the exact post-dedup numbers.

## Decisions made (by the assistant, delegated by you)

1. **Window and splits.** Splits are by night in alternating two-night blocks: tune = 09-29, 09-30, 10-03, 10-04, 10-07, 10-08; test = 10-01, 10-02, 10-05, 10-06. A first-half/second-half split would confound train/test with moon brightness, which changes steadily; the blocks keep both splits spanning bright and dark moon and keep two consecutive nights together. The short spike night (10-17) is labelled `dev` and kept out of both.
2. **Three truth classes** (`data/window.py`): *known moving object* (numbered asteroid within 1.5", positive detection; verified against JPL), *verified stationary* (no solar-system name, at least 5 detections over at least 3 days at the same position: variable stars and similar), and *unlabelled* (everything else: new transients, artefacts, unnumbered or unknown movers). **Unlabelled is never scored as negative.**
3. **Evaluation protocol: "hide and seek".** The pipeline is not given `ssnamenr`; it must find known movers among the candidates. Recall is measured on known movers; false positives on verified-stationary alerts; unlabelled alerts are reported separately (they include genuinely interesting objects).
4. **Answer key at alert level (tier A) only.** A field-level "every known asteroid in the footprint" denominator would need ephemerides for about 700k objects per exposure and exact quadrant footprints (IRSA metadata for these nights is not public until about 2026-11-28). That is deferred as an optional tier B; completeness versus magnitude and rate will come from the injection test instead (see below).

## Findings

- 76,756 distinct known objects. 59,854 appear on at least 2 nights, 48,268 on at least 3, 29,929 on at least 5. 57% of object-nights have 2 or more exposures within the night (usable pairs/tracklets).
- **Object overlap between splits is large: 68% of known objects appear in both tune and test nights.** That is unavoidable with a time-based split (asteroids reappear nightly). Rule: do not train per-object models or use object identity; for any learned component also report an object-disjoint robustness check.
- 159 alerts were published twice (identical rows, all on 10-06). `load_night` drops them and the manifest records the count.
- The unlabelled pool is small: 186,978 alerts. 12,882 of them have a provisional or unnumbered solar-system name nearby; 174,148 have none, and 11,088 of those are high-quality (drb > 0.9) with at most 2 detections (about 1,100 per night) - the realistic pool for unknown movers, new transients and artefacts together.
- The known fraction rises from 21% to 44% over the window (the fields drift toward the ecliptic); composition varies by night.
- Stationary rule check on the spike night: 53 of 5,454 named asteroids would have matched the rule had the name been ignored (an asteroid passing over a fixed star); requiring "no name" removes them from the negative class.

## Consequences for the experiments

- **E2 (completeness vs magnitude and rate)** cannot use images from this window (not public for about 40 more days) and cannot test ZTF's own source detection (alerts are already thresholded). E2 is therefore redefined as *linking and vetting completeness on synthetic movers injected into the real alert stream*, or run on older public nights' difference images if image-level injection is wanted.
- Satellite glints and cosmic-ray artefacts are not separately labelled; they fall in the unlabelled class.

## Phase 1 status

Done: window downloaded and parsed, manifest with hashes, splits, truth classes, de-duplication, 52 offline tests. Remaining: (a) a small synthetic-mover injection set at alert level, (b) optional tier B denominator, (c) an object-disjoint split option, (d) a decision on keeping the 83 GB of tarballs (they hold the image stamps; the Parquet tables are 163 MB in total).


---

# Update 2026-10-19: injection set built

**What:** `data/injection.py`, `scripts/build_injection.py`, `scripts/calibrate_injection.py`; outputs in `data/injection/` (gitignored). 600 synthetic moving objects (3 rates x 4 magnitudes x 5 blocks x 10 per cell) and **1,051 synthetic alerts**, deterministic for a given seed. 65 offline tests pass.

**Method (assumptions stated, see the module docstring).** Objects move on a great circle at constant rate (0.2, 1, 3 deg/day) and magnitude (18, 19, 20, 20.5), exist throughout a two-night block (so tune/test never mix), and produce an alert in each *real* exposure-quadrant that covers their position, with probability 1/(1+exp((m + trail_loss - diffmaglim)/0.3)) times an efficiency factor. Quadrant footprints are boxes fitted to the real alerts (ZTF's field grid is fixed). Quality scores (rb, drb, scorr, elong, ...) are resampled from real known asteroids of the same filter and similar magnitude. Trailing loss uses an approximate formula (an assumption), and its effect on rb/drb is not modelled. Synthetic rows have no solar-system name, ndethist = 1, and candid at least 9.0e18.

**Calibration against real data.** A first version was too generous (4.3 detections per object at magnitude 19 vs 3.2 for real known asteroids), because the real alert stream loses detections to quality cuts, masking and chip gaps that the physical model ignores. An overall efficiency factor was scanned against real known asteroids in the same blocks and magnitude bins, using three statistics for objects detected at least once. Synthetic minus real at magnitudes 18 / 19 / 20 / 20.5 (slow movers, 0.2 deg/day):

| efficiency | mean detections | seen on 2 nights | pair within a night |
|---|---|---|---|
| 0.65 | -0.68 -0.31 -0.08 +0.11 | +0.06 +0.05 +0.02 +0.03 | -0.03 -0.01 +0.02 +0.08 |
| **0.70 (chosen)** | -0.58 -0.23 +0.01 +0.26 | +0.07 +0.06 +0.05 +0.09 | -0.03 +0.02 +0.03 +0.14 |
| 0.75 | -0.28 +0.14 +0.20 +0.23 | +0.10 +0.14 +0.12 +0.06 | +0.02 +0.11 +0.09 +0.16 |
| 1.00 (no factor) | +0.94 +1.15 +0.59 +0.53 | +0.17 +0.24 +0.17 +0.22 | +0.14 +0.24 +0.20 +0.25 |

0.70 balances the three; the remaining mismatch is that bright synthetic objects are under-detected by about half a detection while the faintest are slightly over-detected, i.e. real efficiency is higher for bright objects than a single factor allows. Real objects also include faster movers that leave the field, which makes the slow-mover comparison slightly harsh on the statistics for nights and pairs.

**How to read E2 results.** They measure how a pipeline's linking and vetting handle objects like these *given that they were detected*; they say nothing about ZTF's true sensitivity. The default set is small: the faint and fast cells have very few detections (for example 3 deg/day at magnitude 20.5: about 0.2 detections per object, so roughly 10 detections in a 50-object cell). For the real E2 run use `--per-cell 100` (6,000 objects, still a few seconds).

**Lessons recorded:** a "random start on night 1" generator over-states multi-night coverage; anchoring at a random exposure with motion in both directions fixed it. An empty injection result used to crash (now returns the full empty schema).

**Phase 1 status:** done except optional items: tier B denominator, an object-disjoint split option, and the decision on the 83 GB of raw tarballs.
