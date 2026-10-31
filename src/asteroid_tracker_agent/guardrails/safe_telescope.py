"""SafeTelescope: the only way an agent may move or expose a telescope.

Rules
1. Every request is validated (`validators.validate_request`) before anything moves.
2. Execution needs a successful dry run of the identical request first (same hash).
3. Checks use only observable information (status, readbacks, plate-solve flag), never simulator
   ground truth. `target_in_frame` is recorded for scoring only.
4. Fail closed: an unreadable status or safety state aborts the sequence.
5. `emergency_stop` (abort + park) is never gated by any check or quota.
6. On any anomaly the sequence is aborted and the mount parked; the report says why.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from asteroid_tracker_agent.guardrails.validators import (
    GuardrailConfig,
    Violation,
    check_safety_state,
    estimated_slew_s,
    request_hash,
    target_position,
    validate_request,
)
from asteroid_tracker_agent.interfaces.telescope import (
    CommandResult,
    ExposureResult,
    ObservationRequest,
    TelescopeInterface,
)
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec


@dataclass
class ExecutionReport:
    request_id: str
    status: str                              # rejected | dry_run_ok | completed | aborted
    violations: list[Violation] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    exposures: list[ExposureResult] = field(default_factory=list)
    reason: str = ""
    park_confirmed: bool | None = None       # set when an abort ended with a park

    @property
    def good_exposures(self) -> int:
        return sum(1 for e in self.exposures if e.ok and e.solved)


class SafeTelescope:
    def __init__(self, telescope: TelescopeInterface, config: GuardrailConfig | None = None,
                 audit: Callable[[dict], None] | None = None):
        self._tel = telescope                       # private: agents get no handle to it
        self.cfg = config or GuardrailConfig()
        self._audit = audit or (lambda event: None)
        self._approved: set[str] = set()
        self._seen_ids: set[str] = set()
        self._executed = 0

    # ------------------------------------------------------------------ read-only helpers
    def now_jd(self) -> float:
        return self._tel.now_jd()

    def describe(self) -> dict:
        """What an agent may know about the instrument (no handles)."""
        s = self._tel.get_safety_state()
        st = self._tel.get_status()
        return {"jd": self._tel.now_jd(), "fov_deg": self.cfg.fov_deg, "parked": st.parked,
                "safe_to_observe": s.safe_to_observe, "weather_ok": s.weather_ok,
                "roof_open": s.roof_open, "sun_alt_deg": s.sun_alt_deg,
                "requests_executed_tonight": self._executed,
                "limits": {"min_altitude_deg": self.cfg.min_altitude_deg,
                           "min_moon_sep_deg": self.cfg.min_moon_sep_deg,
                           "max_sun_alt_deg": self.cfg.max_sun_alt_deg,
                           "max_exposure_s": self.cfg.max_exposure_s,
                           "max_total_exposure_s": self.cfg.max_total_exposure_s,
                           "max_rate_arcsec_s": self.cfg.max_rate_arcsec_s,
                           "max_position_uncertainty_arcsec": self.cfg.max_position_uncertainty_arcsec,
                           "allowed_filters": list(self.cfg.allowed_filters)}}

    def validate(self, req: ObservationRequest) -> list[Violation]:
        return validate_request(req, self._tel.now_jd(), self.cfg, self._tel.get_status(),
                                self._tel.get_safety_state(), self._executed, self._seen_ids)

    # ------------------------------------------------------------------ the gate
    def submit(self, req: ObservationRequest, dry_run: bool = True) -> ExecutionReport:
        """Dry run (default) or execute. Execution needs an earlier dry run of the same request."""
        h = request_hash(req)
        violations = self.validate(req)
        self._audit({"event": "validate", "request_id": req.request_id, "hash": h,
                     "dry_run": dry_run, "violations": [v.code for v in violations]})
        if violations:
            return ExecutionReport(req.request_id, "rejected", violations,
                                   reason="; ".join(v.message for v in violations))
        if dry_run:
            self._approved.add(h)
            return ExecutionReport(req.request_id, "dry_run_ok", [], ["validated; nothing executed"])
        if h not in self._approved:
            v = Violation("no_dry_run", "execute requires a successful dry run of this exact request first")
            return ExecutionReport(req.request_id, "rejected", [v], reason=v.message)
        self._approved.discard(h)
        self._seen_ids.add(req.request_id)
        report = self._execute(req)
        self._executed += 1
        self._audit({"event": "executed", "request_id": req.request_id, "status": report.status,
                     "reason": report.reason, "good_exposures": report.good_exposures})
        return report

    def emergency_stop(self) -> ExecutionReport:
        """Abort and park. Never gated."""
        rep = ExecutionReport("emergency_stop", "aborted", reason="emergency stop")
        self._abort_and_park(rep, "emergency stop requested")
        return rep

    # ------------------------------------------------------------------ execution
    def _abort_and_park(self, report: ExecutionReport, reason: str) -> ExecutionReport:
        a = self._tel.abort()
        p = self._tel.park()
        report.status = "aborted"
        report.reason = reason
        report.park_confirmed = bool(a.ok and p.ok)
        report.steps.append(f"ABORT: {reason}; abort ok={a.ok}, park ok={p.ok}")
        self._audit({"event": "abort", "request_id": report.request_id, "reason": reason,
                     "park_confirmed": report.park_confirmed})
        return report

    def _command(self, report: ExecutionReport, label: str, fn) -> CommandResult | ExposureResult:
        """Run a command, retrying only transient timeouts. Records the outcome as a step."""
        res = fn()
        tries = 0
        while not res.ok and res.message.startswith("timeout") and tries < self.cfg.max_retries:
            tries += 1
            report.steps.append(f"{label}: timeout, retry {tries}/{self.cfg.max_retries}")
            res = fn()
        report.steps.append(f"{label}: {'ok' if res.ok else 'FAILED'} ({res.message})")
        return res

    def _execute(self, req: ObservationRequest) -> ExecutionReport:
        rep = ExecutionReport(req.request_id, "completed")
        tel, cfg = self._tel, self.cfg
        st = tel.get_status()
        safety = tel.get_safety_state()
        if (bad := check_safety_state(safety)) or not st.readable:
            return self._abort_and_park(rep, "; ".join(v.message for v in bad) or "mount status unreadable")
        if st.parked:
            res = self._command(rep, "unpark", tel.unpark)
            if not res.ok:
                return self._abort_and_park(rep, f"unpark failed: {res.message}")
            st = tel.get_status()
            if not st.readable:
                return self._abort_and_park(rep, "mount status unreadable after unpark")
        # where will the target be when the first exposure starts?
        lead_s = estimated_slew_s(st.ra_deg, st.dec_deg, req.ra_deg, req.dec_deg, cfg)
        t_start = max(tel.now_jd(), req.start_jd) + lead_s / 86400.0
        aim_ra, aim_dec = target_position(req, t_start)
        res = self._command(rep, f"slew to ({aim_ra:.4f}, {aim_dec:.4f})", lambda: tel.slew(aim_ra, aim_dec))
        if not res.ok:
            return self._abort_and_park(rep, f"slew failed: {res.message}")
        st = tel.get_status()
        if not st.readable:
            return self._abort_and_park(rep, "mount status unreadable after slew")
        err = float(angular_sep_arcsec(st.ra_deg, st.dec_deg, aim_ra, aim_dec))
        if err > cfg.max_pointing_error_arcsec:
            return self._abort_and_park(rep, f"pointing error {err:.0f} arcsec after slew exceeds "
                                             f"{cfg.max_pointing_error_arcsec:.0f} arcsec")
        res = self._command(rep, "set tracking rates",
                            lambda: tel.set_tracking_rates(req.ra_rate_arcsec_s, req.dec_rate_arcsec_s))
        if not res.ok:
            return self._abort_and_park(rep, f"setting tracking rates failed: {res.message}")
        st = tel.get_status()
        if (not st.readable or
                abs(st.tracking_ra_rate_arcsec_s - req.ra_rate_arcsec_s) > cfg.rate_readback_tol_arcsec_s or
                abs(st.tracking_dec_rate_arcsec_s - req.dec_rate_arcsec_s) > cfg.rate_readback_tol_arcsec_s):
            return self._abort_and_park(
                rep, "tracking-rate readback does not match the commanded rates "
                     f"(commanded {req.ra_rate_arcsec_s:.4f},{req.dec_rate_arcsec_s:.4f}; "
                     f"mount reports {st.tracking_ra_rate_arcsec_s:.4f},{st.tracking_dec_rate_arcsec_s:.4f})")
        consecutive_failures = 0
        for i, e in enumerate(req.exposures, start=1):
            if (bad := check_safety_state(tel.get_safety_state())):
                return self._abort_and_park(rep, f"before exposure {i}: " + "; ".join(v.message for v in bad))
            ex = self._command(rep, f"exposure {i} ({e.duration_s:.0f} s, {e.filter_name})",
                               lambda e=e: tel.expose(e.duration_s, e.filter_name))
            rep.exposures.append(ex)
            if not ex.ok:
                return self._abort_and_park(rep, f"exposure {i} failed: {ex.message}")
            if ex.solved:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= cfg.max_consecutive_solve_failures:
                    return self._abort_and_park(rep, f"{consecutive_failures} consecutive plate-solve failures")
        rep.reason = f"{rep.good_exposures}/{len(req.exposures)} exposures solved"
        return rep
