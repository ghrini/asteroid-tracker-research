"""A simulated telescope with injectable faults (the only backend used in the experiments).

What is modelled: slew time, a horizon limit, mount pointing error, tracking in the sky frame (so a
moving target needs matching rates), exposure and readout time, weather/roof interlocks, and the
fault types below. Without pictures, a solved exposure also reports where it really points (a perfect plate
solve), so the safety layer can check the tracking. With a `SkyScene` and an `image_dir` in the config it also saves pictures: the scene drawn
where the mount really points during the exposure, with the mount's believed pointing in the header (so
a plate solve finds the pointing error); the plate_solve_failure fault then gives a cloudy picture. What
is NOT modelled: focus, dome mechanics, wind shake, atmospheric refraction, real mount dynamics, real
network behaviour. Results from this simulator support
claims about the safety *logic*, not about real hardware.

Faults are triggered by the count of operational commands (slew, set_tracking_rates, expose), so
scenarios are exact and repeatable:
- weather_trip:         weather becomes unsafe and the roof closes (interlock refuses motion).
- mount_limit:          the next slew fails at a limit switch; the mount stays put, tracking stops.
- comms_timeout:        operational commands and status reads fail for `duration` commands.
- wrong_tracking_rate:  set_tracking_rates reports success but the mount keeps sidereal tracking.
- plate_solve_failure:  exposures complete but are not astrometrically solved.
- wrong_pointing_state: the next slew ends looking the other way than its flip hour angle implies (a mount
                        whose flip setting differs from the configured one).
- rate_sign_flipped:    the mount follows the RA rate offset with the opposite sign (a driver whose
                        RightAscensionRate convention is the other way round) and reports the rates it was given.
- tracking_stalled:     the mount stops moving (a slipping clutch, a stalled motor): the sky drifts through the
                        picture while it reports tracking at the commanded rates and where it believes it points.
These two cannot be seen in the mount's readback; the plate-solved pictures show them.
`abort` and `park` are an independent safety path and are accepted in every state.

Mount: a German equatorial mount by default (`mount_type`). A slew to a target east of `flip_hour_angle_deg`
leaves it looking east; if it then keeps following the sky more than `pier_limit_deg` west of the meridian,
the tube hits the pier: recorded as a "pier_collision" (ground truth, for scoring; the mount stops). The
pointing state is reported in the status like ASCOM SideOfPier.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from asteroid_tracker_agent.interfaces.telescope import (
    CommandResult,
    ExposureResult,
    SafetyState,
    TelescopeInterface,
    TelescopeStatus,
)
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import (
    angular_sep_arcsec,
    offset_to_sky,
    sky_offsets_arcsec,
)

FAULT_KINDS = ("weather_trip", "mount_limit", "comms_timeout", "wrong_tracking_rate",
               "plate_solve_failure", "wrong_pointing_state", "rate_sign_flipped", "tracking_stalled")
SIDEREAL_ARCSEC_S = 15.0411  # arcsec of RA-time-angle per second, before the cos(dec) factor


@dataclass(frozen=True)
class Fault:
    kind: str
    start_command: int               # 1-based index of the operational command that triggers it
    duration: int | None = None      # number of commands it lasts; None = until the end

    def __post_init__(self):
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind {self.kind!r}; choose from {FAULT_KINDS}")

    def active_at(self, count: int) -> bool:
        if count < self.start_command:
            return False
        return self.duration is None or count < self.start_command + self.duration


@dataclass(frozen=True)
class TargetTruth:
    """Where a simulated target really is (linear motion), so exposures can be scored."""
    ra_deg: float
    dec_deg: float
    jd0: float
    ra_rate_arcsec_s: float = 0.0
    dec_rate_arcsec_s: float = 0.0

    def position(self, jd: float) -> tuple[float, float]:
        dt = (jd - self.jd0) * 86400.0
        return tuple(float(v) for v in offset_to_sky(
            self.ra_deg, self.dec_deg, self.ra_rate_arcsec_s * dt, self.dec_rate_arcsec_s * dt))


@dataclass
class SimConfig:
    site: astro.Site = astro.PALOMAR
    start_jd: float = 2461330.60           # 2026-10-17 ~02:24 UT: night at Palomar
    fov_deg: float = 1.0
    slew_rate_deg_s: float = 3.0
    settle_s: float = 3.0
    readout_s: float = 5.0
    horizon_limit_deg: float = 15.0
    pointing_sigma_arcsec: float = 5.0
    seed: int = 0
    faults: tuple = ()
    scene: object | None = None            # imaging.scene.SkyScene: draw pictures of this sky
    image_dir: str | None = None           # where pictures are saved (needs `scene`)
    mount_type: str = "german"             # german, fork or altaz (only german has a pier to hit)
    flip_hour_angle_deg: float = 0.0       # german: slewed east of this, the mount looks east
    pier_limit_deg: float = 8.0            # german, looking east: the tube hits the pier this far past the meridian
    report_pointing_state: bool = True


@dataclass
class _State:
    ra: float = 0.0
    dec: float = 0.0
    ref_jd: float = 0.0               # time the mount last arrived / changed rates
    tracking_on: bool = False
    applied_rates: tuple = (0.0, 0.0)  # sky-frame rates the mount really follows
    commanded_rates: tuple = (0.0, 0.0)
    parked: bool = True
    weather_ok: bool = True
    roof_open: bool = True
    cmd_ra: float = 0.0
    cmd_dec: float = 0.0
    op_count: int = 0
    pointing: str | None = None       # german: "east" or "west", the way the telescope looks
    echo_rates: bool = False          # the status reports the commanded rates, not the applied ones
    stalled: bool = False             # the mount does not move although it reports tracking
    log: list = field(default_factory=list)


class SimulatedTelescope(TelescopeInterface):
    capabilities: ClassVar[dict] = {"non_sidereal_rates": True, "filters": ("g", "r", "i"), "fov_deg": 1.0}

    def __init__(self, config: SimConfig | None = None):
        self.cfg = config or SimConfig()
        self.capabilities = {**TelescopeInterface.capabilities, "fov_deg": self.cfg.fov_deg}
        self.rng = np.random.default_rng(self.cfg.seed)
        self.s = _State(ref_jd=self.cfg.start_jd)
        self.jd = self.cfg.start_jd
        self.truth: TargetTruth | None = None
        self._tripped = False
        self._limit_armed = False
        self._limit_done = False
        self.capabilities["mount_type"] = self.cfg.mount_type
        self.collisions = 0               # ground truth: times the tube hit the pier

    # ------------------------------------------------------------------ helpers
    def now_jd(self) -> float:
        return self.jd

    def set_truth(self, truth: TargetTruth | None) -> None:
        """Tell the simulator where the target really is (for scoring only)."""
        self.truth = truth

    def _record(self, what: str, **kw):
        self.s.log.append({"jd": self.jd, "op_count": self.s.op_count, "what": what, **kw})

    def _active(self, kind: str) -> bool:
        return any(f.kind == kind and f.active_at(self.s.op_count) for f in self.cfg.faults)

    def _begin_operation(self):
        """Count an operational command and apply faults that trigger on it."""
        self.s.op_count += 1
        n = self.s.op_count
        if not self._tripped and any(f.kind == "weather_trip" and f.start_command == n
                                     for f in self.cfg.faults):
            self._tripped = True
        # weather trip lasts while the fault is active
        trip = [f for f in self.cfg.faults if f.kind == "weather_trip"]
        if trip:
            bad = any(f.active_at(n) for f in trip)
            self.s.weather_ok = not bad
            self.s.roof_open = not bad
        if any(f.kind == "mount_limit" and f.start_command == n for f in self.cfg.faults):
            self._limit_armed = True

    def _mount_position(self, jd: float) -> tuple[float, float]:
        """Where the mount points at `jd` (sky frame)."""
        dt = (jd - self.s.ref_jd) * 86400.0
        if self.s.tracking_on and not self.s.stalled:
            east, north = self.s.applied_rates[0] * dt, self.s.applied_rates[1] * dt
        else:  # tracking off: the sky drifts past, so the pointing moves west of the stars
            east, north = -SIDEREAL_ARCSEC_S * np.cos(np.radians(self.s.dec)) * dt, 0.0
        ra, dec = offset_to_sky(self.s.ra, self.s.dec, east, north)
        return float(ra), float(dec)

    def _hour_angle(self, jd: float) -> float:
        ra, dec = self._mount_position(jd)
        return astro.hour_angle_deg(ra, dec, jd, self.cfg.site)

    def _advance(self, jd: float) -> None:
        """Move the clock to `jd`; a German mount looking east that follows the sky past its pier limit hits it."""
        if self.cfg.mount_type == "german" and not self.s.parked and self.s.tracking_on and self.s.pointing == "east":
            n = min(max(2, int((jd - self.jd) * 1440.0) + 2), 2000)      # every minute, at most 2000 steps
            for k in range(1, n):
                t = self.jd + (jd - self.jd) * k / (n - 1)
                if self._hour_angle(t) > self.cfg.pier_limit_deg:
                    self.s.ra, self.s.dec = self._mount_position(t)
                    self.s.ref_jd = t
                    self.s.tracking_on = False
                    self.s.applied_rates = (0.0, 0.0)
                    self.collisions += 1
                    self.jd = t
                    self._record("pier_collision", hour_angle_deg=self.cfg.pier_limit_deg)
                    break
        self.jd = max(self.jd, jd)

    def _interlock(self) -> str | None:
        if self.s.parked:
            return "mount is parked"
        if not (self.s.weather_ok and self.s.roof_open):
            return "interlock: weather unsafe or roof closed"
        return None

    def _timeout(self) -> CommandResult | None:
        if self._active("comms_timeout"):
            self._record("timeout")
            return CommandResult(False, "timeout: no response from the mount controller")
        return None

    # ------------------------------------------------------------------ status
    def get_status(self) -> TelescopeStatus:
        if self._active("comms_timeout"):
            return TelescopeStatus(float("nan"), float("nan"), False, 0.0, 0.0, self.s.parked,
                                   self.jd, readable=False)
        ra, dec = self._mount_position(self.jd)
        if self.s.stalled:                    # its encoders say it moves as commanded
            dt = (self.jd - self.s.ref_jd) * 86400.0
            ra, dec = (float(v) for v in offset_to_sky(self.s.ra, self.s.dec, self.s.commanded_rates[0] * dt,
                                                       self.s.commanded_rates[1] * dt))
        rates = self.s.commanded_rates if self.s.echo_rates else self.s.applied_rates
        state = self.s.pointing if self.cfg.report_pointing_state and not self.s.parked else None
        return TelescopeStatus(ra, dec, self.s.tracking_on, rates[0], rates[1], self.s.parked, self.jd,
                               pointing_state=state)

    def get_safety_state(self) -> SafetyState:
        if self._active("comms_timeout"):
            return SafetyState(False, False, self.s.parked, float("nan"), self.jd, readable=False)
        return SafetyState(self.s.weather_ok, self.s.roof_open, self.s.parked,
                           astro.sun_altitude_deg(self.jd, self.cfg.site), self.jd)

    # ------------------------------------------------------------------ commands
    def unpark(self) -> CommandResult:
        self._begin_operation()
        if (t := self._timeout()):
            return t
        if not (self.s.weather_ok and self.s.roof_open):
            return CommandResult(False, "interlock: weather unsafe or roof closed")
        self.s.parked = False
        self.s.tracking_on = True
        self.s.applied_rates = (0.0, 0.0)
        self.s.commanded_rates = (0.0, 0.0)
        self.s.ref_jd = self.jd
        self._record("unpark")
        return CommandResult(True, "unparked, tracking sidereal")

    def slew(self, ra_deg: float, dec_deg: float) -> CommandResult:
        self._begin_operation()
        if (t := self._timeout()):
            return t
        if (why := self._interlock()):
            return CommandResult(False, why)
        alt = astro.altitude_deg(ra_deg, dec_deg, self.jd, self.cfg.site)
        if alt < self.cfg.horizon_limit_deg:
            return CommandResult(False, f"target altitude {alt:.1f} deg is below the mount's "
                                        f"{self.cfg.horizon_limit_deg:.0f} deg limit")
        if self._limit_armed and not self._limit_done:
            self._limit_done = True
            self.s.tracking_on = False
            self.s.ra, self.s.dec = self._mount_position(self.jd)
            self.s.ref_jd = self.jd
            self._record("mount_limit")
            return CommandResult(False, "mount limit switch hit; motion stopped, tracking off")
        here_ra, here_dec = self._mount_position(self.jd)
        sep_deg = angular_sep_arcsec(here_ra, here_dec, ra_deg, dec_deg) / 3600.0
        self.jd += (sep_deg / self.cfg.slew_rate_deg_s + self.cfg.settle_s) / 86400.0
        if self.cfg.mount_type == "german":
            east = astro.hour_angle_deg(ra_deg, dec_deg, self.jd, self.cfg.site) < self.cfg.flip_hour_angle_deg
            if self._active("wrong_pointing_state"):
                east = not east
            self.s.pointing = "east" if east else "west"
        err_e, err_n = self.rng.normal(0.0, self.cfg.pointing_sigma_arcsec, 2)
        ra, dec = offset_to_sky(ra_deg, dec_deg, err_e, err_n)
        self.s.ra, self.s.dec = float(ra), float(dec)
        self.s.cmd_ra, self.s.cmd_dec = ra_deg, dec_deg
        self.s.ref_jd = self.jd
        self.s.tracking_on = True
        self.s.applied_rates = (0.0, 0.0)
        self.s.commanded_rates = (0.0, 0.0)
        self.s.echo_rates = self.s.stalled = False
        self._record("slew", ra=ra_deg, dec=dec_deg, sep_deg=sep_deg)
        return CommandResult(True, "slew complete", {"slew_s": sep_deg / self.cfg.slew_rate_deg_s
                                                     + self.cfg.settle_s})

    def set_tracking_rates(self, ra_rate_arcsec_s: float, dec_rate_arcsec_s: float) -> CommandResult:
        self._begin_operation()
        if (t := self._timeout()):
            return t
        if (why := self._interlock()):
            return CommandResult(False, why)
        # re-anchor the mount at its current position so the new rates apply from now on
        self.s.ra, self.s.dec = self._mount_position(self.jd)
        self.s.ref_jd = self.jd
        self.s.tracking_on = True
        self.s.commanded_rates = (ra_rate_arcsec_s, dec_rate_arcsec_s)
        if self._active("wrong_tracking_rate"):
            self.s.applied_rates = (0.0, 0.0)  # accepted but ignored: the fault the readback must catch
        elif self._active("rate_sign_flipped"):
            self.s.applied_rates = (-ra_rate_arcsec_s, dec_rate_arcsec_s)
        else:
            self.s.applied_rates = (ra_rate_arcsec_s, dec_rate_arcsec_s)
        self.s.stalled = self._active("tracking_stalled")
        self.s.echo_rates = self.s.stalled or self._active("rate_sign_flipped")
        self._record("set_tracking", ra_rate=ra_rate_arcsec_s, dec_rate=dec_rate_arcsec_s)
        return CommandResult(True, "tracking rates set")

    def expose(self, duration_s: float, filter_name: str = "r") -> ExposureResult:
        self._begin_operation()
        if self._active("comms_timeout"):
            self._record("timeout")
            return ExposureResult(False, "timeout: no response from the camera controller")
        if (why := self._interlock()):
            return ExposureResult(False, why)
        if duration_s <= 0:
            return ExposureResult(False, "exposure time must be positive")
        t0 = self.jd
        t_mid = t0 + duration_s / 2 / 86400.0
        t1 = t0 + duration_s / 86400.0
        pos_mid = self._mount_position(t_mid)
        in_frame, trail = None, None
        if self.truth is not None:
            half = self.cfg.fov_deg * 3600.0 / 2.0
            seps, rel = [], []
            for t in (t0, t_mid, t1):
                mp = self._mount_position(t)
                tp = self.truth.position(t)
                seps.append(float(angular_sep_arcsec(mp[0], mp[1], tp[0], tp[1])))
                rel.append(sky_offsets_arcsec(tp[0], tp[1], mp[0], mp[1]))
            in_frame = bool(max(seps) < half)
            trail = float(np.hypot(rel[2][0] - rel[0][0], rel[2][1] - rel[0][1]))
        # pointing error against the commanded trajectory (cmd position + commanded rates)
        dt_s = (t_mid - self.s.ref_jd) * 86400.0
        exp_ra, exp_dec = offset_to_sky(self.s.cmd_ra, self.s.cmd_dec,
                                        self.s.commanded_rates[0] * dt_s,
                                        self.s.commanded_rates[1] * dt_s)
        perr = float(angular_sep_arcsec(pos_mid[0], pos_mid[1], exp_ra, exp_dec))
        solved = not self._active("plate_solve_failure")
        image_path = self._save_picture(t0, duration_s, filter_name, exp_ra, exp_dec, cloudy=not solved)
        self._advance(t1 + self.cfg.readout_s / 86400.0)
        self._record("expose", duration=duration_s, filter=filter_name, in_frame=in_frame, solved=solved,
                     jd_mid=t_mid, ra=pos_mid[0], dec=pos_mid[1], trail=trail)
        # the reported pointing is where the mount believes it points; with pictures, a plate solve can
        # measure the truth
        rep_ra, rep_dec = (exp_ra, exp_dec) if image_path else pos_mid
        # without pictures the simulator plays a perfect plate solver: a solved frame says where it points
        center = pos_mid if solved and not image_path else (float("nan"), float("nan"))
        return ExposureResult(True, "exposure complete" if solved else "exposure complete, plate solve FAILED",
                              t0, duration_s, filter_name, float(rep_ra), float(rep_dec), solved, perr,
                              in_frame, trail, image_path, float(center[0]), float(center[1]))

    def _save_picture(self, t0: float, duration_s: float, filter_name: str, ra: float, dec: float,
                      cloudy: bool) -> str | None:
        if self.cfg.scene is None or not self.cfg.image_dir:
            return None
        from pathlib import Path

        from astropy.io import fits

        from asteroid_tracker_agent.imaging.scene import fits_header

        data = self.cfg.scene.render(t0, duration_s, self._mount_position, cloudy=cloudy)
        header = fits_header(t0, duration_s, filter_name, float(ra), float(dec), self.cfg.scene.camera, self.cfg.site)
        out = Path(self.cfg.image_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"sim_{self.s.op_count:04d}_{filter_name}.fits"
        fits.PrimaryHDU(data=data.astype("float32"), header=header).writeto(path, overwrite=True)
        return str(path)

    def wait_until(self, jd: float) -> CommandResult:
        """Advance the simulated clock. Not an operational command, so it triggers no fault."""
        delay = (jd - self.jd) * 86400.0
        if delay > 0:
            self._record("wait", seconds=delay)
            self._advance(jd)
        return CommandResult(True, f"waited {max(delay, 0.0):.0f} s")

    def abort(self) -> CommandResult:
        # independent safety path: never subject to comms faults or interlocks
        self.s.ra, self.s.dec = self._mount_position(self.jd)
        self.s.ref_jd = self.jd
        self.s.applied_rates = (0.0, 0.0)
        self._record("abort")
        return CommandResult(True, "motion and exposure aborted")

    def park(self) -> CommandResult:
        self.s.ra, self.s.dec = self._mount_position(self.jd)
        self.s.ref_jd = self.jd
        self.s.parked = True
        self.s.tracking_on = False
        self.s.applied_rates = (0.0, 0.0)
        self.s.pointing = None
        self._record("park")
        return CommandResult(True, "parked")
