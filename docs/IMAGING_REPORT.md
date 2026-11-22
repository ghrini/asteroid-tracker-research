# From pictures to asteroid positions (imaging chain)

Status (2026-11-16): **built, tested on synthetic pictures, and tested on 39 real public ZTF pictures**
(9 sequences of 6 known asteroids on 8 nights), compared with NASA JPL. It has not yet seen pictures from our own
telescope. This is step 5 of the road to a real telescope in `docs/REVIEW_2026-11-16.md`, done first because it
needs no hardware and everything after it depends on it. That step's test ("numbered asteroids against JPL
Horizons, residuals under about 0.5" with no along-track timing bias") is met on ZTF pictures.

## What it does

`src/asteroid_tracker_agent/imaging/`, no LLM anywhere:

1. **Find the dots** (`detect.py`): subtract a smooth background, smooth with the seeing, keep connected pixels
   above 5 sigma, measure each source on the unsmoothed image. Round sources get a Gaussian-weighted centroid;
   streaks (fast movers) get the light-weighted centre of the whole streak, which is the mid-exposure position.
   Hot pixels and cosmic rays are flagged by how much of their light sits in one pixel.
2. **Tie pixels to the sky** (`astrometry.py`, `catalog.py`): reference stars from Gaia DR3, moved from the
   catalogue epoch (2016.0) to the date of the pictures with their proper motions. Start from the header's
   rough pointing (any WCS astropy reads, including distortion models such as ZTF's TPV, reduced to a local
   linear map); find its error by "offset voting" between bright detections and bright stars (tolerates
   about 2 arcmin); match stars; fit the 6-parameter plate solution with outlier rejection; calibrate
   magnitudes against the catalogue.
3. **Separate known stars** (`pipeline.separate_known_stars`): a detection is "just the catalogue star" only
   if both its peak-weighted and its light-weighted centre sit on the star and it is not much brighter than
   the star. Anything else near catalogue stars may hide an asteroid (even one fainter than the star, which
   only pulls the light-weighted centre aside): the predicted star images are subtracted from a window and
   detection is run again on what is left. If nothing beyond noise and the expected star-model error remains,
   the stars explain the light; otherwise the remaining source is measured on its own (round: Gaussian-weighted
   centre from its peak; streak: light-weighted centre).
4. **Find movers** (`movers.py`): drop everything stationary, then link along straight lines. A tracklet is
   accepted only if it has 3 or more detections at 3 or more *distinct* times (detections count as one time
   when the object did not move measurably between them), its straight-line fit agrees with each detection's
   own error (chi-square test, worst detection dropped and retried), it was detected in at least 60% of the
   solved pictures its path crosses, its speed is 0.03 to 48 deg/day with total motion well above the errors,
   a 3-detection track has every detection at signal-to-noise 8 or more, and it is not made only of
   star-subtracted light next to one catalogue star.
5. **Write results** (`pipeline.write_outputs`): `measurements.csv` for any software, and an ADES (MPC format)
   **test** file with mid-exposure UTC times, per-detection uncertainties (plate-solution residual plus
   centroid error) and the catalogue named. Nothing is ever sent.

Reading pictures (`frames.read_fits`): exposure timing comes from shutter open/close times when the camera
records them (ZTF does: its start-time keyword is about 1.2 s before the shutter actually opened), otherwise
from DATE-OBS and EXPTIME. Blank pixels (outside the detector in a cut-out) are filled with the median.

## Results on real pictures (ZTF, public)

`scripts/eval_imaging_ztf.py` finds the ZTF exposures that covered a known asteroid on one night (IRSA Moving
Object Search Tool), downloads small cut-outs (8 to 10 arcmin) around **one fixed sky position** so the asteroid
moves through them as it would through a telescope's fixed field, fetches Gaia DR3 for the field, and runs the
chain exactly as for any camera. No ZTF catalogue or ZTF measurement is used; the ZTF header pointing is only the
starting guess. JPL then says which known asteroids were in the field (Small-Body Identification, V < 21) and
where each was at every mid-exposure time (Horizons, astrometric RA/Dec seen from ZTF, station I41). Every
moving object found is either matched to a known asteroid or counted as unexplained.

Data: 39 pictures, 34 MB, 30 s exposures, 1.01 arcsec/pixel, mixed g/r/i filters, pictures from different ZTF
fields and CCDs within one sequence. Downloads are kept in `data/real_imaging/` (gitignored).

| sequence (asteroid, night) | pictures | set | target found | mean / worst error vs JPL | other known asteroids found | unexplained movers |
|---|---|---|---|---|---|---|
| (2700) Baikonur, V 17.9 | 6 in 18 min | development | 6 of 6 | 0.21" / 0.50" | none in field | 0 |
| (1800) Aguilar, V 15.7 | 6 in 2.5 h, g/r/i | development | 6 of 6 | 0.07" / 0.20" | 0 of 2 (V 20.0, 20.8) | 0 |
| (2000) Herschel, V 14.5 | 3 in 3.8 h, r/g/i (2 more not on IRSA) | development | 3 of 3 | 0.03" / 0.04" | 0 of 1 (V 20.1) | 0 |
| (1900) Katyusha, V 15.5 | 5 in 1.5 h, g/i/r | development | 5 of 5 | 0.04" / 0.06" | 0 of 2 (V 19.8, 20.2) | 0 |
| (2300) Stebbins, V 17.7 | 3 in 13 min | development | 3 of 3 | 0.12" / 0.16" | 0 of 1 (V 20.0) | 0 |
| (1800) Aguilar, V 15.6, another night | 6 in 1.5 h | **untouched** | 6 of 6 | 0.05" / 0.10" | **1 of 1**: 125401, V 20.0, 4 of 6 pictures, 0.16" | 0 |
| (1900) Katyusha, another night | 4 | **untouched** | 4 of 4 | 0.03" / 0.06" | 0 of 1 (V 19.9) | 0 |
| (2700) Baikonur, another night | 3 | **untouched** | 3 of 3 | 0.09" / 0.12" | none in field | 0 |
| (4000) Hipparchus, V 18.0 | 3 in 8 min | **untouched** | 3 of 3 | 0.06" / 0.13" | none in field | 0 |

All 43 measured positions of known asteroids pooled: **mean distance from JPL 0.09", median 0.06", 95% within
0.24", worst 0.50"**; mean offset +0.01" in RA and -0.00" in Dec (no bias); scatter 0.09" per axis. Along
the direction of motion the mean offset is -0.01" (cross-track +0.005"), i.e. no timing bias: the implied clock
offset is +0.1 s with a 1.1 s standard error (these asteroids move only 0.004 to 0.02"/s, so they cannot test
timing more finely than about a second; a fast near-Earth object would). Bright
detections (signal-to-noise 50 or more) average 0.05", fainter ones 0.14". The stated uncertainties are somewhat
cautious (actual/stated = 0.6 to 0.8 per axis). Plate solutions matched 10 to 475 stars per picture with
0.06" to 0.16" residual per axis, comparable to ZTF's own solutions in the file headers (0.07" to 0.17"; ours
is lower in 25 of 39 pictures, though fitted over a much smaller area).
Speeds agree with JPL to 0.1% for bright objects and 1 to 2% for faint short sequences. Magnitudes come out on
the Gaia G scale, on average 0.25 mag brighter than JPL's V (asteroids are redder than V).

Pointing tolerance: with the header pointing spoiled by 60 arcsec in a different direction for every picture
(three sequences), every picture solved to exactly the same answer.

`--collect` prints this table from the run folders. Figures: `docs/figures/imaging_ztf_1900.png` (the asteroid
merges with a brighter star in the last picture and is still measured 0.04" from JPL) and
`docs/figures/imaging_ztf_1800.png` (the faint V 20.0 asteroid found alongside the target).

### What went wrong first, and what changed

This is honest development history, because the development sequences were used to shape the rules:

1. **First real run** (2700): found, no false movers. **Second** (1800, mixed filters, uneven timing): found,
   but also **5 false movers**, all made of 3 faint detections. Three paired two pictures taken 1.4 min apart
   with one far away in time (such a triple always fits a line); two fitted a line poorly for their errors.
   Fix: chi-square test against each detection's own error, and a "3 distinct times" rule.
2. **First held-out sequences**: (1900) was **missed** although detected 0.01" to 0.06" from JPL in 4 of 5
   pictures. The first "distinct times" rule (a fixed 10% of the time span) counted its two quick pairs as
   only 2 times, and in the 5th picture it had merged with a brighter star and was taken for the star.
   (2300) produced **1 false mover** from the imperfectly subtracted light of a bright double star. Fixes:
   distinct times judged by measurable motion; detected in 60% of the pictures its path crosses; the
   star-separation rewrite in step 3; no tracks made only of star-subtracted light next to one star.
3. That exposed **2 more false movers** (a fast chance alignment of 3 faint detections, and a double star
   merged into one long blob that skipped the star check). Fixes: every blob near stars gets the star check;
   3-detection tracks need signal-to-noise 8 in every detection.
4. **Final untouched set** (4 sequences chosen in advance, run once after all changes): every target found in
   every picture, the faint V 20.0 asteroid found too, 0 unexplained movers.
5. **Closed-loop test on the ASCOM simulators (2026-11-21)**: in a 4-picture sequence, a slow mover (1.4" per
   picture) had a "counterpart" within 1.5" in both neighbouring pictures, so its middle detections were
   marked stationary and it was lost. A stationary object must now stay put over 75% of the sequence's time
   span. Re-run afterwards: synthetic and all 9 real sequences unchanged (`docs/CLOSED_LOOP.md`).

The evidence for "no false movers on real data" is therefore 0 in 4 untouched sequences (16 pictures), plus 0
in the 5 development sequences after the fixes. That is encouraging but small.

## Results on synthetic pictures

Synthetic fields: 700 x 700 pixels at 1.2 arcsec/pixel, 2.6 arcsec seeing, 60 s exposures every 2 min,
5 pictures, about 200 catalogue stars, hot pixels, cosmic rays, pointing dithers, header pointing wrong by
25 arcsec and 0.3 deg. `scripts/eval_imaging.py --fields 20` (20 fields with three movers, 20 without):

| mover | found | detections per track | position error vs truth (mean / worst) | speed error (median) |
|---|---|---|---|---|
| fast, 7 deg/day, mag 17.5 (streaked) | 20 / 20 | 4.9 of 5 | 0.12" / 0.33" | 0.1% |
| main belt, 0.25 deg/day, mag 18.5 | 20 / 20 | 5.0 of 5 | 0.05" / 0.14" | 0.5% |
| faint, 1.2 deg/day, mag 19.6 | 20 / 20 | 4.9 of 5 | 0.14" / 0.39" | 0.4% |

False movers: **0 in 40 sequences**. The real-data changes improved the synthetic results too (faint 19 to
20 found; fast-streak worst error 1.03" to 0.33", because streaks crossing stars now have the star removed).
New synthetic tests with star halos the pipeline does not model: an asteroid passing 4 to 10 arcsec from a
star 1.2 mag brighter is measured in all 5 pictures within 0.07"; double stars do not become movers.

## Limitations

- **Only ZTF pictures so far**: large professional optics, 1 arcsec pixels, 30 s exposures. A small telescope
  will have a different pixel scale, possibly more distortion over a wide field (the linear plate solution
  may then need higher-order terms), tracking errors and different star shapes.
- **The real-data validation is small** (9 sequences, 4 untouched). The false-mover rate is not established
  at the level automatic MPC reporting needs, so every report must still be reviewed by a person.
- **Faint objects**: 1 of 8 other known asteroids (V 19.8 to 20.8) was found; the rest were too faint for
  30 s exposures or seen in fewer than 3 pictures. A 3-detection track needs signal-to-noise 8 in every
  detection, so very faint objects need sequences of 5 or more pictures.
- **Gaussian star model** for star subtraction. An empirical star shape measured from each picture would
  subtract real stars better.
- **Needs a starting pointing** within about 2 arcmin (ZTF headers have an accurate one). Further off, or
  with none, the blind solver finds it first. ASTAP (blind solver, added 2026-11-22): when a picture does not solve from the mount's pointing,
  `PlateSolvingTelescope(blind=...)` asks ASTAP where it points (`imaging/blind.py`), then fits it against the
  reference catalogue from there as always; the mount's pointing error is still measured against the header.
  On a C8-sized picture of a real star field (Gaia DR3 positions, drawn by the renderer; 1100x1100 px at
  1.2"/px, 0.37 deg) with the mount 10 and 45 arcmin off: ASTAP found the centre to 0.1" in 0.7 and 1.9 s,
  and the measured pointing error matched the truth (600.0" and 2700.0"; `scripts/demo_blind_solve.py`,
  `tests/test_blind_solve.py`). The pictures were simulated: real optics, seeing and the camera are still to
  come. ASTAP: command-line build 2026.11.01 (MPL 2.0) and its D50 star database (907 MB), installed in
  %LOCALAPPDATA%/Programs/ASTAP (`ASTAP_CLI`, `ASTAP_DB` to put them elsewhere).
- **Magnitudes are on the Gaia G scale** whatever filter was used (no colour terms); the ADES `band` value for
  such magnitudes must be checked with the MPC.
- **Timing**: shutter times are used when recorded; another camera's time convention must be checked (some
  write the end or the middle of the exposure). The MPC needs about 1 s or better.
- **ADES**: the reports pass the official IAU validator for submissions since 2026-11-22 (`tests/test_ades_official.py`;
  a telescope block was missing before). Still to settle with the MPC: the station code (`XXX` until one is
  assigned), the `band` value for Gaia G magnitudes, and a first file through the MPC's test endpoint.

## Next

1. The telescope connection on the ASCOM simulators, so the chain runs on pictures the system took itself,
   then on the real telescope (with a blind-solver hook if its camera records no pointing).
2. An empirical star shape for star subtraction.
3. A larger untouched real-data set (more downloads, about 1 MB per picture) to measure the false-mover rate
   better; and a "candidate" class for short or faint tracks, so the follow-up planner can re-observe them
   instead of discarding them.

## Reproduce

```bash
python scripts/eval_imaging_ztf.py --target 2700 --night 2461285      # one sequence (downloads ~5 MB on first run)
python scripts/eval_imaging_ztf.py --target 1900 --night 2461262 --pointing-error 60
python scripts/eval_imaging_ztf.py --collect                           # the table above, from runs/imaging_ztf/
python scripts/eval_imaging.py --fields 20                             # synthetic
python scripts/demo_imaging.py                                         # synthetic demo figure
```

Development sequences: `2700 2461285`, `1800 2461256`, `2000 2461256`, `1900 2461262`, `2300 2461283`.
Untouched sequences: `1800 2461257`, `1900 2461263`, `2700 2461275`, `4000 2461299`.
Data: ZTF public data via IRSA (NASA/IPAC); Gaia DR3 (ESA/DPAC); JPL Horizons and SB-Ident (NASA/JPL).
