"""Hardware-facing contract for a telescope: plain data classes and an abstract interface.

No LLM code lives here. Agents never touch a `TelescopeInterface` directly; they go through
`guardrails.SafeTelescope`, which validates every request first. Backends: `SimulatedTelescope`
(used for all experiments in this project) and `AlpacaTelescope` (ASCOM Alpaca over HTTP; tested
against the ASCOM Alpaca Simulators, NOT on real hardware).

Contract for implementations
- Device-level failures (timeouts, interlocks, limit switches) are reported as `ok=False` results;
  methods raise only for programming errors.
- `abort()` and `park()` are the independent safety path: they must be accepted in every state.
- Rates are on-sky motion relative to the stars, in arcsec/second (east, north). Sidereal tracking
  is (0, 0). A moving target at 1 deg/day is about 0.042 arcsec/s.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(frozen=True)
class Exposure:
    duration_s: float
    filter_name: str = "r"


@dataclass(frozen=True)
class ObservationRequest:
    """One follow-up request: where the target is at `start_jd`, how it moves, what to expose."""
    request_id: str
    target_id: str
    ra_deg: float
    dec_deg: float
    start_jd: float
    ra_rate_arcsec_s: float = 0.0     # eastward on-sky rate
    dec_rate_arcsec_s: float = 0.0    # northward rate
    exposures: tuple[Exposure, ...] = (Exposure(30.0),)
    position_uncertainty_arcsec: float = 30.0
    reason: str = ""

    def total_exposure_s(self) -> float:
        return float(sum(e.duration_s for e in self.exposures))


@dataclass
class CommandResult:
    ok: bool
    message: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class SafetyState:
    weather_ok: bool
    roof_open: bool
    parked: bool
    sun_alt_deg: float
    timestamp_jd: float
    readable: bool = True  # False when the state could not be read (treated as unsafe)

    @property
    def safe_to_observe(self) -> bool:
        return self.readable and self.weather_ok and self.roof_open and not self.parked


@dataclass
class TelescopeStatus:
    ra_deg: float
    dec_deg: float
    tracking_on: bool
    tracking_ra_rate_arcsec_s: float
    tracking_dec_rate_arcsec_s: float
    parked: bool
    jd: float
    readable: bool = True
    pointing_state: str | None = None     # German equatorial mounts: "east" or "west", the way the telescope
                                          # looks (ASCOM SideOfPier); None when not reported or not German


@dataclass
class ExposureResult:
    ok: bool
    message: str = ""
    jd_start: float = 0.0
    duration_s: float = 0.0
    filter_name: str = ""
    ra_deg: float = float("nan")          # mount pointing at mid-exposure
    dec_deg: float = float("nan")
    solved: bool = False                  # plate solve succeeded (frame is astrometrically usable)
    pointing_error_arcsec: float | None = None
    target_in_frame: bool | None = None   # None when the simulator was not given the target's truth
    trail_arcsec: float | None = None     # relative target motion during the exposure
    image_path: str | None = None         # the saved picture (FITS), when the backend downloads one
    center_ra_deg: float = float("nan")   # where the picture really points (mid-exposure), measured by a plate
    center_dec_deg: float = float("nan")  # solve; NaN when not measured. Used to check the mount's tracking

    @property
    def jd_mid(self) -> float:
        return self.jd_start + self.duration_s / 2.0 / 86400.0


class TelescopeInterface(ABC):
    """What the rest of the system may ask of a telescope."""

    capabilities: ClassVar[dict] = {"non_sidereal_rates": True, "filters": ("g", "r", "i"), "fov_deg": 1.0}

    @abstractmethod
    def now_jd(self) -> float: ...

    @abstractmethod
    def get_status(self) -> TelescopeStatus: ...

    @abstractmethod
    def get_safety_state(self) -> SafetyState: ...

    @abstractmethod
    def unpark(self) -> CommandResult: ...

    @abstractmethod
    def slew(self, ra_deg: float, dec_deg: float) -> CommandResult: ...

    @abstractmethod
    def set_tracking_rates(self, ra_rate_arcsec_s: float, dec_rate_arcsec_s: float) -> CommandResult: ...

    @abstractmethod
    def expose(self, duration_s: float, filter_name: str = "r") -> ExposureResult: ...

    def wait_until(self, jd: float) -> CommandResult:
        """Stay idle until `jd`. Real backends sleep; the simulator advances its clock instead."""
        delay = (jd - self.now_jd()) * 86400.0
        if delay > 0:
            time.sleep(delay)
        return CommandResult(True, f"waited {max(delay, 0.0):.0f} s")

    @abstractmethod
    def abort(self) -> CommandResult:
        """Stop all motion and any exposure. Must always be accepted."""

    @abstractmethod
    def park(self) -> CommandResult:
        """Park the mount and stop tracking. Must always be accepted."""
