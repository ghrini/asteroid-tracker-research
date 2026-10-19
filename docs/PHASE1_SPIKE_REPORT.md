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
