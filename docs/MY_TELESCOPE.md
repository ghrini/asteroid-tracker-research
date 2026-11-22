# The owner's telescope: Celestron C8 on an Advanced VX mount

Written 2026-11-22, before any test on this telescope. What fits already, what has to be set, and what is still
unknown. Figures marked *unverified* come from forums or general experience, not from Celestron.

## What fits already

- **German equatorial mount.** The Advanced VX is one, which is what the safety layer assumes by default
  (`GuardrailConfig(mount_type="german")`): meridian and pier-side limits, the check after every slew of which
  side the mount chose (ASCOM `SideOfPier`), parking before the mount would follow a target into its limits, and
  the watchdog (`docs/TELESCOPE_CONNECTION.md`).
- **Tracking checked from the pictures.** Whatever the mount's RA-rate convention, the plate-solved pictures
  show whether it follows the commanded motion (`check_tracking`); `AlpacaTelescope(ra_rate_sign=-1)` if not.
- **Rate offsets are optional.** Whether the Celestron driver supports RA/Dec rate offsets
  (`CanSetRightAscensionRate`) is read at connect. Without them the mount tracks at the sidereal rate, which is
  what the night loop uses anyway; following fast objects at their own rate would then not be possible.

## The optics: a narrow field

The C8 has a 203 mm aperture and a 2032 mm focal length (f/10); with Celestron's 0.63x reducer about 1280 mm
(f/6.3). Pixel scale = 206.265 x pixel size (um) / focal length (mm); field = 3438 arcmin x sensor size (mm) /
focal length (mm). For example, with 3.76 um pixels and a 13.2 mm wide sensor:

| | pixel scale | field width |
|---|---|---|
| f/10 (2032 mm) | 0.38"/px (0.76" binned 2x2) | 22 arcmin |
| f/6.3 reducer (1280 mm) | 0.61"/px | 35 arcmin |

So the field is 0.3 to 0.6 deg, not the 1 deg the defaults assume. To set once the camera is known:
`GuardrailConfig(fov_deg=...)` (it also sets the largest position uncertainty accepted, half the half-field) and
`AlpacaTelescope(pixel_scale_arcsec=...)`.

What this means for the goal: a C8 is a good instrument for **measuring** asteroids (known ones, and objects on
the MPC's NEO Confirmation Page) to about magnitude 19 to 20 with stacked short exposures. Finding *new* ones by
sweeping the sky is hard with a field this small: the professional surveys cover the sky thousands of times
faster. The moving-object search still runs on every field, and anything not identified as known is reported as
"unknown" (not "new"; the MPC decides).

## The mount: settings to read off the hand controller

- **RA limits** (Menu > Scope Setup > RA Limits; Celestron knowledge base, general for its equatorial mounts with
  hand-control firmware 4.15 or later, not confirmed for the Advanced VX): degrees, from +40 to -20; the default
  is -6 on both sides, i.e. the mount may follow a target about 6 deg (24 minutes of time) past the meridian.
  Set `GuardrailConfig(past_meridian_deg=...)` and the watchdog's `--past-meridian-min` at or inside that, for
  example 5 deg / 20 min for a -6 deg limit. The program then keeps 2 minutes inside it, and the watchdog acts
  at it. The default `past_meridian_deg=0` (never past the meridian) is safe in any case.
- **Meridian** (GoTo side preference): which side the mount chooses for a target near the meridian. The gate
  expects a target east of `flip_hour_angle_deg` (default: the meridian) to be observed looking east, and stops
  if the mount reports otherwise after a slew. Check which side it picks just east and just west of the meridian
  in the first daylight test.
- **Daylight test, covers on, before any night:** slew to targets east and west of the meridian and read
  `SideOfPier` (sets `pier_west_looks_east`); let it track to the RA limit and check that nothing touches; and
  park from there. The ASCOM simulator could not park from past the meridian; a real mount should.
- **Periodic error.** The RA worm turns once every 8 to 10 minutes (forum figures, *unverified*). Unguided, it
  smears stars at 2032 mm within tens of seconds, and it moves the picture centre by several arcsec in a few
  minutes. Plan: measure it on the first night (a 15-minute series of sidereal pictures, plate-solved), then set
  `tracking_tol_arcsec` (default 10) above it, and consider PEC (Celestron's PECTool) or a guide camera.
- **Pointing after a GoTo** is typically a few arcmin off on mounts of this class (*unverified* for this one). The
  plate solver here needs the picture's centre within about 2 arcmin of the header pointing; further off, ASTAP
  (installed 2026-11-22, with the D50 star database meant for fields like the C8's) finds it first: on
  simulated C8-sized pictures 10 and 45 arcmin off it found the centre to 0.1" in about 1 to 2 s.

## Reports

`ades.celestron_c8(reducer=..., pixel_scale_arcsec=..., array_size=...)` is the telescope block for the MPC reports
(design Schmidt-Cassegrain, aperture 0.203 m, f/10 or f/6.3; the detector set once the camera is known). Reports
with it pass the official IAU validator for submissions (`tests/test_ades_official.py`).

## Connecting it to this program

The program talks ASCOM Alpaca (network). The Advanced VX connects to a Windows PC by USB, through the NexStar+
hand controller or the mount's own port, and Celestron's Windows software (CPWI) or the Celestron ASCOM driver
drives it. To reach that from here, either an Alpaca bridge (ASCOM Remote, which serves an installed ASCOM
driver over Alpaca) or a small direct ASCOM (COM) backend is needed. Both need installs, not done yet.

## Still needed from the owner

- A camera: there is none yet. Any astronomy camera with an ASCOM driver works with this program (a DSLR or
  mirrorless camera too, less easily); for asteroids on a C8 look for pixels of about 3.8 to 5.9 um (about 0.6
  to 1 arcsec per pixel with the 0.63x reducer), a sensor large enough for a field of 0.3 to 0.6 deg, and
  exposure times it records accurately (the MPC wants about 1 s or better). Monochrome is more sensitive;
  colour works. Nothing needs buying for the work so far: it runs on simulated cameras and archive pictures.
- The site, rounded to about 0.1 deg (only rounded values ever leave this computer), and its height.
- The hand controller's RA limit values and Meridian setting, and the hand controller firmware version.
- How the mount connects (USB to the hand controller, or WiFi), and whether there is a guide camera.
