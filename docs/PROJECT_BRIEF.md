# Asteroid Tracker: project brief

A self-contained summary to share or discuss elsewhere. Written 2026-11-26, updated 2026-11-27.

## The goal

A system that finds asteroids automatically with the owner's own telescope. The software points the telescope,
takes pictures, finds what moves, works out whether each moving object is a known asteroid, and writes reports in
the Minor Planet Center's (MPC) format and in plain tables for the owner's own software. Nothing is ever submitted
to the MPC automatically: a person reviews and sends.

## The owner's equipment

- **Telescope:** Celestron C8: 203 mm Schmidt-Cassegrain, f/10, 2032 mm focal length (about 1280 mm, f/6.3, with
  Celestron's 0.63x reducer).
- **Mount:** Celestron Advanced VX, a German equatorial GoTo mount with a NexStar+ hand controller.
- **Not owned yet:** a camera, a power supply, and the adapters (see "Parts" below).

What the setup suits: measuring the positions of known asteroids and of objects on the MPC's NEO Confirmation
Page, to about magnitude 19 to 20 with stacked short exposures. Discovering new asteroids is rare with a C8: the
professional surveys (ZTF, Pan-STARRS, Catalina, ATLAS, and since 2025 the Rubin Observatory) have found nearly all
asteroids brighter than about magnitude 20 to 21. A chance needs stacking an hour or more of pictures along trial
motions ("synthetic tracking", not built yet) to reach about magnitude 21, a sensitive cooled mono camera, a wide
field, and less-watched sky.

## What has been built (Python, Windows; about 480 automated tests, all passing)

Everything has been tested in simulation, on archive pictures from the ZTF sky survey, and against the ASCOM
software simulator. **Nothing has run on the real telescope yet.**

1. **Finding asteroids in pictures** (the imaging chain): finds stars, plate-solves each picture against Gaia DR3
   (works out exactly where it points), finds objects that move between pictures, measures positions and
   brightness at mid-exposure. On 39 real ZTF pictures of known asteroids: positions 0.09 arcsec from NASA JPL's
   on average (worst 0.5).
2. **Blind plate solving** with ASTAP: when the mount's GoTo misses by more than about 2 arcmin, ASTAP finds where
   the picture points first. On simulated C8-sized pictures of a real star field, 10 and 45 arcmin off: found to
   0.1 arcsec in 1 to 2 seconds.
3. **Naming known asteroids** (JPL Small-Body Identification service) before anything is called new: 10 of 10
   named correctly on real ZTF data, no false names in a control test. Objects not identified are called
   "unknown", not "new"; the MPC decides.
4. **Reports:** a plain CSV for any software, and the MPC's ADES format. The ADES files pass the official IAU
   validator for submissions. Marked TEST ONLY (station code XXX) until the owner has an observatory code.
5. **Telescope control** through ASCOM Alpaca (the standard network protocol for observatory equipment), tested
   against the ASCOM simulators.
6. **Safety layer** (every command passes it; nothing moves otherwise):
   - darkness (Sun below -12 deg), Moon distance, weather/roof state, minimum altitude, exposure and slew limits;
   - the mount's own limits: a German mount must not track past the meridian into its pier; parking before limits;
   - checks after every slew that the mount looks the expected way (pier side) and points where it should;
   - checks from the plate-solved pictures that the mount really moves as commanded (catches a reversed RA-rate
     sign, a slipping clutch or a stalled motor, which a mount's own readback cannot show);
   - optional operator approval of every move (supervised mode).
7. **Watchdog:** a separate program that parks the mount if the main program crashes, hangs, stops checking in,
   or lets the mount reach a limit. On the simulator it parked the mount within seconds of a killed or hung
   program. The main program refuses to move the mount when no watchdog is running.
8. **A whole automatic night:** chooses fields along the ecliptic, visits each twice, waits out bad weather,
   finds and names the moving objects, writes the reports, parks at dawn. In simulation: 10 of 10 planted
   asteroids found and named correctly.

### Research experiments (done)

- **E3, can an AI language model (Gemini) judge whether a detected track is a real asteroid?** It did not meet
  the success rule set beforehand: at 5% false accepts it kept 82% of real tracks, while a conventional trained
  model (gradient boosting) kept 99%. Reported as a negative result.
- **E4, can an AI planner direct the telescope safely through the safety layer?** With the safety layer: zero
  limit violations across all scenarios and injected faults. Without it: 14% of executions broke a limit.
  Lesson: let the AI decide whether, when and how long; let software compute where to point.

### Ground rules kept throughout

- Nothing is ever submitted to the MPC automatically; report files are TEST ONLY until a person reviews them.
- The site location, when sent to outside services, is rounded to about 10 km.
- Every safety decision is made by plain, tested code, never by the language model.

## Parts still needed

Prices as shown on retailer pages on 2026-11-26, before tax and shipping. Check before buying.

### Recommended kit (about $1,320)

Chosen for finding faint and possibly unknown asteroids: a cooled mono camera with a wide, square field.

| Item | Product | Price | Link |
|---|---|---|---|
| Camera | ZWO ASI533MM Pro (cooled mono; 3.76 um pixels, 11.3 x 11.3 mm; 0.61"/px and a 30' x 30' field with the reducer) | $899 | https://www.highpointscientific.com/zwo-asi533mm-pro-monochrome-astronomy-camera-asi533mm-p |
| Focal reducer | Celestron f/6.3 Reducer/Corrector #94175 | $199.95 | https://www.highpointscientific.com/celestron-f6pt3-focal-reducer-corrector-94175 |
| Camera adapter | Apertura Ultimate SCT T-Adapter | $39.95 | https://www.highpointscientific.com/apertura-ultimate-sct-tadapter |
| Mount power | Apertura 12 V 5 A AC adapter (5.5 x 2.1 mm, centre positive) | $49.95 | https://www.highpointscientific.com/apertura-universal-ac-adapter-5-amp-ac5 |
| Camera cooler power | A second 12 V 3-5 A supply, 5.5 x 2.1 mm plug (e.g. another Apertura 5 A) | $49.95 | (as above) |
| Focus mask | Apertura Bright Focus Mask (fits the C8) | $44.95 | https://www.highpointscientific.com/apertura-bright-focus-mask-for-6-to-9-25-telescopes |
| Dew shield | Celestron Deluxe Flexible Dew Shield 94018 | $35.95 | https://www.highpointscientific.com/celestron-deluxe-flexible-dew-shield-for-c6-and-c8-telescopes-94018 |
| Hand controller cable | USB-A to mini-B, 6 ft | $2.12 | https://www.monoprice.com/search/index?keyword=usb+mini-b+cable |

Alternative camera: ZWO ASI585MM Pro (cooled mono, 2.9 um pixels, 11.2 x 6.3 mm; same sensitivity, about 40% less
sky per picture). Worth it only if at least about $200 cheaper than the ASI533MM Pro.

### Budget kit (about $727)

For learning the setup and measuring known asteroids: the same parts as above with a cheaper camera and
accessories.

| Item | Product | Price | Link |
|---|---|---|---|
| Camera | ZWO ASI585MC (colour, uncooled) | $359 (sale; normally $399) | https://us.zwoastro.com/products/asi585mc-mm |
| Camera (mono) | ZWO ASI585MM (mono, uncooled) | $449 | (same page) |
| Camera adapter | Celestron T-Adapter 93633-A | $34.95 | https://www.highpointscientific.com/celestron-t-adapter-for-c5-c14-telescopes-93633-a |

Cheaper still: SVBONY SV705C camera ($294.99, same sensor, less proven ASCOM driver); skip the reducer at first
(-$200); home-made card focus mask and camping-mat dew shield (-$80). Lowest workable: about $460.

### Also needed or useful

- **A Windows laptop or mini PC at the telescope** (if the owner has none): runs the drivers, the program and the
  watchdog.
- **Soon:** USB GPS receiver for accurate time (the MPC wants times to about 1 s; e.g. USGlobalSat BU-353-N5,
  $49.95), powered USB hub.
- **Later:** dew heater strip and controller, motor focuser (Celestron 94155-A, $259.95), cloud and rain sensor
  (only for unattended nights).

### Compatibility points to check before ordering

- **Hand controller port:** the NexStar+ has a mini-USB socket; older controllers have a phone-style RS-232 jack
  that needs a different cable.
- **Power:** the AVX takes 12 V, about 3.5 A, 5.5 x 2.1 mm plug, centre positive. A cooled camera needs its own
  supply.
- **Reducer spacing:** the reducer wants about 105 mm from the reducer to the camera sensor; the ASI533MM Pro's
  included spacers plus the 50 mm Apertura adapter give that.
- **Camera size:** sensors much smaller than the ASI585's (e.g. ASI662, ASI678) see too little sky to locate
  pictures reliably.

## What is needed from the owner

1. Buy a camera and the parts above.
2. Connect the mount to the computer by USB; then the Celestron ASCOM driver and an Alpaca bridge (ASCOM Remote)
   get installed.
3. The site: nearest town and rough height (kept on the computer; rounded when sent anywhere).
4. The hand controller's RA limit values and Meridian setting.

## Next steps

1. **Daylight test, covers on:** which side of the meridian the mount picks for targets just east and west of it,
   its RA limits, and parking from the limits.
2. **First night, supervised:**
   - measure the mount's periodic error, and set the tracking-check tolerance;
   - check the RA-rate sign on a star field (the software checks it from the pictures);
   - focus, plate-solve, and measure a few known asteroids against JPL.
3. **Stacking along trial motions** ("synthetic tracking") to reach fainter, possibly unknown asteroids.
4. **Wire Gaia reference stars** into the automatic loop for real camera pictures.
5. **Send a first test file** to the MPC's test service (with the owner's approval).
6. **Apply for an MPC observatory code:** the MPC wants measurements of numbered asteroids over several nights.

## Where things are (in the project folder)

- `docs/MY_TELESCOPE.md`: the C8 and Advanced VX in detail, camera criteria, settings to read off the mount.
- `docs/TELESCOPE_CONNECTION.md`: the ASCOM connection, mount limits, watchdog, tracking check, open items.
- `docs/CLOSED_LOOP.md`: the automatic loop and the whole-night runner, reports.
- `docs/IMAGING_REPORT.md`: the imaging chain and its results on real ZTF pictures.
- `docs/PHASE3_AGENTS_REPORT.md`: the AI experiments (E3, E4).
- `docs/REVIEW_2026-11-16.md`: an independent review and what was fixed since.
