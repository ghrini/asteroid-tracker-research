# From pictures to asteroid positions (imaging chain)

Status: **built and tested on synthetic pictures only (2026-11-16).** Not yet run on real telescope images. This is step 5 of the road to a real telescope in `docs/REVIEW_2026-11-16.md`, done before steps 2 to 4 because it needs no hardware and everything after it depends on it.

## What it does

`src/asteroid_tracker_agent/imaging/`, no LLM anywhere:

1. **Find the dots** (`detect.py`): subtract a smooth background, smooth with the seeing, keep connected pixels above 5 sigma, measure each source on the unsmoothed image. Round sources get a Gaussian-weighted centroid. Streaks (fast movers) get the light-weighted centre of the whole streak, which is the mid-exposure position. Hot pixels and cosmic rays are flagged by how much of their light sits in one pixel.
2. **Tie pixels to the sky** (`astrometry.py`): start from the header's rough pointing; find its error by "offset voting" between bright detections and bright catalogue stars (tolerates up to 2 arcmin); match stars; fit the classical 6-parameter plate solution with outlier rejection; calibrate magnitudes against the catalogue.
3. **Separate known stars** (`pipeline.separate_known_stars`): a detection is "just the catalogue star" only if it is at the star's position and about as bright as the star should be. A detection near a star but clearly brighter (an asteroid passing a star) has the predicted star light subtracted and is re-measured.
4. **Find movers** (`movers.py`): drop everything stationary (catalogue stars, objects at the same sky position in most pictures, the same pixel in most pictures). Link the rest along straight lines across pictures; at least 3 detections, speed 0.03 to 48 deg/day, small fit residual, total motion well above the position errors.
5. **Write results** (`pipeline.write_outputs`): `measurements.csv` for any software, and an ADES (MPC format) **test** file with mid-exposure UTC times, per-detection uncertainties (plate-solution residual plus centroid error), and the photometric catalogue named. Nothing is ever sent.

Supporting pieces: `frames.py` (a picture plus start time, exposure, rough pointing; FITS read/write), `projection.py` (tangent-plane projection), `synth.py` (synthetic pictures with known answers).

## Results on synthetic pictures

Synthetic fields: 700 x 700 pixels at 1.2 arcsec/pixel, 2.6 arcsec seeing, 60 s exposures every 2 minutes, 5 pictures, about 200 catalogue stars, 6 hot pixels, 4 to 8 cosmic-ray hits per picture, 3 arcsec pointing dithers, and a header pointing that is wrong by 25 arcsec and 0.3 deg. Movers are drawn as streaks along their motion.

`scripts/eval_imaging.py --fields 20` (20 fields with three movers in random directions, 20 fields with none):

| mover | found | detections per track | position error vs truth (mean / worst) | speed error (median) |
|---|---|---|---|---|
| fast, 7 deg/day, mag 17.5 (streaked) | 20 / 20 | 5.0 of 5 | 0.14" / 1.03" | 0.1% |
| main belt, 0.25 deg/day, mag 18.5 | 20 / 20 | 5.0 of 5 | 0.05" / 0.14" | 0.5% |
| faint, 1.2 deg/day, mag 19.6 | 19 / 20 | 4.8 of 5 | 0.14" / 0.39" | 0.4% |

False movers: **0 in 40 sequences** (the 20 fields with movers and 20 empty fields with hot pixels and extra cosmic rays). Plate solutions matched about 120 stars per picture with a 0.11 arcsec residual, and recovered the pixel scale to 0.01%. Magnitudes came out within about 0.05 mag.

One problem found and fixed during development: a slow asteroid passing a faint catalogue star was measured about 1 arcsec off (the star's light pulled the centre) and one of its detections was thrown away as "the star". The brightness-aware star test and the star subtraction in step 3 fixed it (errors 0.001 to 0.07 arcsec on that case, regression-tested).

`scripts/demo_imaging.py` draws `docs/figures/imaging_demo.png` and writes the CSV and ADES test file for one field.

## Limitations (all matter for real pictures)

- **Synthetic only.** The simulator has no optical distortion, flat-field errors, saturation, variable seeing, clouds, colour terms or differential refraction. A linear plate solution is enough here; real wide fields may need a higher-order fit.
- **Needs a starting pointing.** The header's rough pointing must be within about 2 arcmin. A camera that records none needs a blind plate solver first (ASTAP or astrometry.net, free).
- **Needs a reference catalogue.** Real use needs Gaia DR3 stars for the field (a network query). The code takes any table of ra, dec, mag.
- **Gaussian star images assumed** for star subtraction and centring; real optics are less tidy.
- **Fast streaks crossing stars** are the weak case (worst error 1.03 arcsec in the evaluation); streak-crossing-star subtraction is not implemented.
- **Timing comes from the file header.** The MPC needs about 1 s or better (tighter for fast objects); the computer clock must be synchronised (NTP or GPS) and the camera's start-time convention checked.
- **ADES details** (`stn` placeholder `XXX`, catalogue code `Gaia3`) must be checked against the MPC's own validator and test endpoint before any real use.

## Next

1. Run it on real public images with known asteroids (ZTF science images from IRSA, Gaia DR3 for the field), comparing positions with JPL Horizons. This needs downloads.
2. A blind-solver hook (ASTAP) for cameras without a pointing in the header.
3. Then the telescope connection on the ASCOM simulators, so the chain can run on pictures the system took itself.
