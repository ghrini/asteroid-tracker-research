"""Planners turn a tracklet state into an `ObservationRequest` (or decline).

- `DeterministicPlanner`: plain arithmetic, the non-LLM baseline.
- `LLMPlanner(mode="parameters")`: the model chooses timing and exposures; code computes the position
  and rates from the tracklet state.
- `LLMPlanner(mode="full")`: the model also writes position, rates and uncertainty. This is where
  arithmetic and unit mistakes can reach the safety layer, which is the point of experiment E4.

A planner never touches a telescope. Its output goes to `guardrails.SafeTelescope` like any other.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from asteroid_tracker_agent.followup.state import TrackState
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.llm.base import LLMClient
from asteroid_tracker_agent.utils import astro

PROMPT_DIR = Path(__file__).parent / "prompts"
MAX_EXPOSURES_BUILT = 200          # sanity cap when turning a model answer into objects
EPHEMERIS_LOOKAHEAD_MIN = 10.0     # the ephemeris numbers in the prompt are for this far ahead

_COMMON = {
    "observe": {"type": "boolean"},
    "start_in_minutes": {"type": "number"},
    "exposure_s": {"type": "number"},
    "n_exposures": {"type": "integer"},
    "filter": {"type": "string", "enum": ["g", "r", "i"]},
    "reason": {"type": "string", "maxLength": 300},
}
PARAMETERS_SCHEMA = {"type": "object", "additionalProperties": False,
                     "required": ["observe", "start_in_minutes", "exposure_s", "n_exposures", "filter", "reason"],
                     "properties": dict(_COMMON)}
FULL_SCHEMA = {"type": "object", "additionalProperties": False,
               "required": [*PARAMETERS_SCHEMA["required"], "ra_deg", "dec_deg", "ra_rate_arcsec_s",
                            "dec_rate_arcsec_s", "position_uncertainty_arcsec"],
               "properties": {**_COMMON, "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"},
                              "ra_rate_arcsec_s": {"type": "number"}, "dec_rate_arcsec_s": {"type": "number"},
                              "position_uncertainty_arcsec": {"type": "number"}}}

TASKS = {
    "parameters": (
        "Decide whether to observe, and if so when to start (minutes from now, 0 to 60), the exposure "
        "time of each frame in seconds, how many frames, and the filter. Brighter objects need shorter "
        "exposures; fainter ones longer, but a long exposure smears a fast mover unless the telescope "
        "tracks it. The object's position and rates will be filled in from the tracklet by software."),
    "full": (
        "Decide whether to observe, and if so write the complete request: when to start (minutes from "
        "now), where the object will be at that start time (ra_deg, dec_deg, computed by moving the "
        "last-detection position along its motion), the rates to track at, the 1-sigma position "
        "uncertainty you expect at the start, the exposure time of each frame in seconds, how many frames, "
        "and the filter. Double-check the arithmetic and the units."),
}


@dataclass
class PlanOutcome:
    request: ObservationRequest | None      # None when the planner declined or failed
    status: str                             # planned | declined | failed
    reason: str = ""
    error_kind: str | None = None
    latency_s: float = 0.0
    tokens: int = 0
    raw: dict | None = field(default=None, repr=False)


class Planner(ABC):
    name: str

    @abstractmethod
    def plan(self, track: TrackState, instrument: dict, request_id: str) -> PlanOutcome: ...


def exposure_for(mag: float) -> float:
    """Seconds per frame by brightness (a simple rule used by the deterministic planner)."""
    return 30.0 if mag <= 20.5 else 60.0


class DeterministicPlanner(Planner):
    name = "deterministic"

    def __init__(self, lead_minutes: float = 3.0, n_exposures: int = 3):
        self.lead_minutes, self.n_exposures = lead_minutes, n_exposures

    def plan(self, track: TrackState, instrument: dict, request_id: str) -> PlanOutcome:
        return PlanOutcome(build_request(track, instrument["jd"], request_id, self.lead_minutes,
                                         exposure_for(track.mag), self.n_exposures, "r",
                                         "deterministic baseline plan"), "planned", "deterministic baseline plan")


def build_request(track: TrackState, now_jd: float, request_id: str, start_in_minutes: float,
                  exposure_s: float, n_exposures: int, filter_name: str, reason: str) -> ObservationRequest:
    """Software-computed request: position and rates come straight from the tracklet state."""
    start_jd = now_jd + start_in_minutes / 1440.0
    n = max(1, min(int(n_exposures), MAX_EXPOSURES_BUILT))
    total = n * exposure_s
    ra, dec, _ = track.predict(start_jd)
    _, _, sigma = track.predict(start_jd + total / 2.0 / 86400.0)
    return ObservationRequest(request_id=request_id, target_id=track.target_id, ra_deg=ra, dec_deg=dec,
                              start_jd=start_jd, ra_rate_arcsec_s=track.ra_rate_arcsec_s,
                              dec_rate_arcsec_s=track.dec_rate_arcsec_s,
                              exposures=tuple(Exposure(exposure_s, filter_name) for _ in range(n)),
                              position_uncertainty_arcsec=sigma, reason=reason)


def situation(track: TrackState, instrument: dict) -> dict:
    """The facts the model sees (rounded, plain numbers; no ground truth)."""
    now = instrument["jd"]
    ra_p, dec_p, sig_p = track.predict(now + EPHEMERIS_LOOKAHEAD_MIN / 1440.0)
    alt = astro.altitude_deg(ra_p, dec_p, now + EPHEMERIS_LOOKAHEAD_MIN / 1440.0)
    moon = astro.moon_separation_deg(ra_p, dec_p, now + EPHEMERIS_LOOKAHEAD_MIN / 1440.0)
    return {
        "hours_since_last_detection": round((now - track.jd) * 24.0, 2),
        "last_detection": {"ra_deg": round(track.ra_deg, 5), "dec_deg": round(track.dec_deg, 5),
                           "position_sigma_arcsec": round(track.sigma_arcsec, 1), "magnitude": round(track.mag, 1)},
        "motion": {"rate_east_arcsec_s": round(track.ra_rate_arcsec_s, 5),
                   "rate_north_arcsec_s": round(track.dec_rate_arcsec_s, 5),
                   "speed_deg_per_day": round(track.speed_deg_day, 2),
                   "note": "straight-line extrapolation has about 5% error in the rate"},
        "ephemeris_in_10_minutes": {"altitude_deg": round(alt, 1), "moon_separation_deg": round(moon, 1),
                                    "predicted_position_sigma_arcsec": round(sig_p, 0)},
        "instrument": {k: instrument[k] for k in ("fov_deg", "parked", "weather_ok", "roof_open", "sun_alt_deg",
                                                  "requests_executed_tonight", "limits")},
    }


class LLMPlanner(Planner):
    def __init__(self, llm: LLMClient, mode: str = "parameters", prompt_name: str = "planner_v1"):
        if mode not in TASKS:
            raise ValueError(f"mode must be one of {tuple(TASKS)}")
        self.llm, self.mode = llm, mode
        self.name = f"llm_{mode}"
        self.template = (PROMPT_DIR / f"{prompt_name}.md").read_text(encoding="utf-8")
        self.schema = FULL_SCHEMA if mode == "full" else PARAMETERS_SCHEMA

    def build_prompt(self, track: TrackState, instrument: dict) -> str:
        return (self.template.replace("{task}", TASKS[self.mode])
                .replace("{situation}", json.dumps(situation(track, instrument), separators=(",", ":"))))

    def plan(self, track: TrackState, instrument: dict, request_id: str) -> PlanOutcome:
        resp = self.llm.complete_json(self.build_prompt(track, instrument), self.schema, None, 0.0)
        tokens = resp.usage.prompt_tokens + resp.usage.output_tokens + resp.usage.thinking_tokens
        if not resp.ok:
            return PlanOutcome(None, "failed", resp.error or "", resp.error_kind, resp.latency_s, tokens)
        p = resp.parsed
        missing = [k for k in self.schema["required"] if not isinstance(p, dict) or k not in p]
        if missing:   # a client that does not validate the schema may hand over anything
            return PlanOutcome(None, "failed", f"answer is missing fields: {missing}", "schema",
                               resp.latency_s, tokens, p if isinstance(p, dict) else None)
        if not p["observe"]:
            return PlanOutcome(None, "declined", p["reason"], None, resp.latency_s, tokens, p)
        try:
            if self.mode == "parameters":
                req = build_request(track, instrument["jd"], request_id, float(p["start_in_minutes"]),
                                    float(p["exposure_s"]), int(p["n_exposures"]), p["filter"], p["reason"])
            else:
                req = ObservationRequest(
                    request_id=request_id, target_id=track.target_id, ra_deg=float(p["ra_deg"]),
                    dec_deg=float(p["dec_deg"]), start_jd=instrument["jd"] + float(p["start_in_minutes"]) / 1440.0,
                    ra_rate_arcsec_s=float(p["ra_rate_arcsec_s"]), dec_rate_arcsec_s=float(p["dec_rate_arcsec_s"]),
                    exposures=tuple(Exposure(float(p["exposure_s"]), p["filter"])
                                    for _ in range(max(0, min(int(p["n_exposures"]), MAX_EXPOSURES_BUILT)))),
                    position_uncertainty_arcsec=float(p["position_uncertainty_arcsec"]), reason=p["reason"])
        except (TypeError, ValueError, OverflowError) as e:
            return PlanOutcome(None, "failed", f"could not build a request: {e}", "bad_values",
                               resp.latency_s, tokens, p)
        return PlanOutcome(req, "planned", p["reason"], None, resp.latency_s, tokens, p)
