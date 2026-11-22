"""SafeTelescope: the only way an agent may move or expose a telescope.

Rules
1. Every request is validated (`validators.validate_request`) before anything moves.
2. Execution needs a successful dry run of the identical request first (same hash).
3. Execution happens at the requested start time, never earlier. A dry run may approve a request
   planned up to `max_lead_hours` ahead, but execution waits for the start (at most
   `max_wait_for_start_s`, otherwise it is refused) and validates the request again at the real
   execution time before anything moves.
4. Checks use only observable information (status, readbacks, plate-solve flag), never simulator
   ground truth. `target_in_frame` is recorded for scoring only.
5. Fail closed: an unreadable or stale status or safety state, an exception from the backend, or a
   command that does not finish in time aborts the sequence and parks the mount.
6. Every backend command runs under a monitor that polls the safety state while it runs and aborts
   the moment it turns unsafe, not only between exposures.
7. Before each exposure the sky is checked again for that exposure's real time (altitude, Moon, Sun).
8. A completed sequence returns the mount to sidereal tracking and verifies the readback;
   `end_session` parks the mount at the end of a night.
9. `emergency_stop`, `end_session` and `idle_until` are never gated by any check or quota.
10. Supervised mode: with an `approver`, every execution also needs the operator's yes (after a successful
    dry run, before anything moves). No yes, an error in the approver, or no way to ask means no.
11. Mount limits (`validators.check_mount`): hour angle, declination, zenith (alt-az) and, for a German
    equatorial mount, the meridian: checked when planning, for the whole remaining sequence right after the
    slew (with the pointing state the mount reports; a state other than the expected one, i.e. a different
    flip setting in the mount, aborts), and before every exposure. A mount type other than the configured
    one (as the backend reports it) is refused.
12. A mount left following the stars after a sequence is parked at once if it would reach a limit within
    `min_safe_tracking_s`; and before any wait (`idle_until`, the wait for a start time) that would carry it
    past a limit.
13. Tracking from the pictures (`validators.check_tracking`): from the second plate-solved picture of a
    sequence on, the measured picture centres must move as commanded. A mount only echoes the rates it was
    given, so a reversed RA-rate convention, a slipping clutch or a stalled motor are seen only here; the
    sequence is aborted and the mount parked.
14. Watchdog (`guardrails.watchdog`): with a `heartbeat`, the gate tells a separate watchdog process that
    it is alive and when it will check in next (every second while a command runs, before every wait, after
    every request). With `Heartbeat(require_watchdog=True)` nothing moves unless the watchdog reports in,
    watches this heartbeat and has not tripped: checked at every validation and before every exposure.

Not covered here: the watchdog runs on the same computer. The mount's firmware limits, the safety monitor and
a roof controller that parks the mount before closing remain the last line if the computer or the network
dies. See docs/REVIEW_2026-11-16.md and docs/TELESCOPE_CONNECTION.md.
"""
from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from asteroid_tracker_agent.guardrails.validators import (
    GuardrailConfig,
    Violation,
    check_mount,
    check_safety_state,
    check_sky_window,
    check_tracking,
    estimated_slew_s,
    expected_pointing_state,
    rates_match,
    request_hash,
    sequence_end_jd,
    target_position,
    tracking_residuals,
    tracking_safe_until,
    validate_request,
)
from asteroid_tracker_agent.guardrails.watchdog import Heartbeat
from asteroid_tracker_agent.interfaces.telescope import (
    CommandResult,
    ExposureResult,
    ObservationRequest,
    TelescopeInterface,
)
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec

SAFETY_CODES = {"weather_unsafe", "roof_closed", "safety_unreadable", "safety_stale", "backend_error",
                "watchdog_not_ready"}


@dataclass
class ExecutionReport:
    request_id: str
    status: str                              # rejected | dry_run_ok | completed | aborted | parked
    violations: list[Violation] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    exposures: list[ExposureResult] = field(default_factory=list)
    reason: str = ""
    park_confirmed: bool | None = None       # set when the gate parked the mount: abort and park acknowledged
    park_verified: bool | None = None        # ... and the mount's own status reports it parked (None: unreadable)

    @property
    def good_exposures(self) -> int:
        return sum(1 for e in self.exposures if e.ok and e.solved)


class SafeTelescope:
    def __init__(self, telescope: TelescopeInterface, config: GuardrailConfig | None = None,
                 audit: Callable[[dict], None] | None = None,
                 approver: Callable[[ObservationRequest, str], bool] | None = None,
                 heartbeat: Heartbeat | None = None):
        """approver: supervised mode. Called as approver(request, summary_text) before every execution;
        anything but True (including an exception) refuses the request.
        heartbeat: tells a watchdog process this program is alive (and, if it requires one, refuses to move
        the mount unless the watchdog reports in); see `guardrails.watchdog`."""
        self._tel = telescope                       # private: agents get no handle to it
        self.cfg = config or GuardrailConfig()
        self._audit = audit or (lambda event: None)
        self._approver = approver
        self._approved: set[str] = set()
        self._seen_ids: set[str] = set()
        self._executed = 0
        self._safe_until: float | None = None    # a mount left tracking reaches a limit at this time
        self._hb = heartbeat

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
                           "allowed_filters": list(self.cfg.allowed_filters),
                           "mount_type": self.cfg.mount_type,
                           "hour_angle_range_h": [self.cfg.hour_angle_min_deg / 15.0, self.cfg.hour_angle_max_deg / 15.0],
                           "declination_range_deg": [self.cfg.dec_min_deg, self.cfg.dec_max_deg],
                           "past_meridian_min": self.cfg.past_meridian_deg * 4.0}}

    def validate(self, req: ObservationRequest) -> list[Violation]:
        return self._validate(req, self._seen_ids)

    def watchdog_problem(self) -> str | None:
        """Why the mount may not move for lack of a watchdog (None: fine, or none required)."""
        if self._hb is None:
            return None
        try:
            return self._hb.watchdog_problem()
        except Exception as exc:                        # fail closed
            return f"the watchdog status could not be checked: {type(exc).__name__}: {exc}"

    def _watchdog_violations(self) -> list[Violation]:
        problem = self.watchdog_problem()
        return [Violation("watchdog_not_ready", problem)] if problem else []

    def _beat(self, activity: str, within_s: float | None = None) -> None:
        if self._hb is not None:
            with contextlib.suppress(Exception):        # a heartbeat that fails goes stale: the watchdog parks
                self._hb.beat(activity, within_s)

    def _beat_between_requests(self, activity: str) -> None:
        if self._hb is not None:
            self._beat(activity, self._hb.between_requests_s)

    def _validate(self, req: ObservationRequest, seen_ids: set) -> list[Violation]:
        tel = self._tel
        v = validate_request(req, tel.now_jd(), self.cfg, tel.get_status(), tel.get_safety_state(),
                             self._executed, seen_ids)
        mount = (getattr(tel, "capabilities", None) or {}).get("mount_type")
        if mount and mount != self.cfg.mount_type:
            v.append(Violation("mount_type_mismatch", f"the mount reports itself as {mount!r} but the limits are "
                                                      f"set for {self.cfg.mount_type!r}: configure mount_type first"))
        v += self._watchdog_violations()
        return v

    # ------------------------------------------------------------------ the gate
    def submit(self, req: ObservationRequest, dry_run: bool = True) -> ExecutionReport:
        """Dry run (default) or execute. Execution needs an earlier dry run of the same request."""
        try:
            return self._submit(req, dry_run)
        finally:
            self._beat_between_requests(f"between requests (last: {req.request_id}, "
                                        f"{'dry run' if dry_run else 'executed'})")

    def _submit(self, req: ObservationRequest, dry_run: bool) -> ExecutionReport:
        h = request_hash(req)
        violations = self._checked(lambda: self.validate(req))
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
        early_s = (req.start_jd - self._tel.now_jd()) * 86400.0
        if early_s > self.cfg.max_wait_for_start_s:     # the approval is kept: submit again nearer the start
            v = Violation("too_early", f"start time is {early_s / 60:.0f} min away; execution waits at most "
                                       f"{self.cfg.max_wait_for_start_s / 60:.0f} min, so submit it nearer the start")
            return ExecutionReport(req.request_id, "rejected", [v], reason=v.message)
        if self._approver is not None:
            summary = self.request_summary(req)
            try:
                yes = self._approver(req, summary) is True
            except Exception as exc:                    # a broken approval path is a no
                yes = False
                summary += f"\n(approver failed: {type(exc).__name__}: {exc})"
            self._audit({"event": "operator", "request_id": req.request_id, "approved": yes})
            if not yes:
                v = Violation("not_approved", "the operator did not approve this request; nothing moved")
                return ExecutionReport(req.request_id, "rejected", [v], reason=v.message)
        self._approved.discard(h)
        self._seen_ids.add(req.request_id)
        try:
            report = self._execute(req)
        except Exception as exc:                        # fail closed: whatever went wrong, stop and park
            report = ExecutionReport(req.request_id, "aborted")
            self._abort_and_park(report, f"unexpected error: {type(exc).__name__}: {exc}")
        self._executed += 1
        self._audit({"event": "executed", "request_id": req.request_id, "status": report.status,
                     "reason": report.reason, "good_exposures": report.good_exposures})
        return report

    def emergency_stop(self) -> ExecutionReport:
        """Abort and park. Never gated."""
        rep = ExecutionReport("emergency_stop", "aborted", reason="emergency stop")
        self._abort_and_park(rep, "emergency stop requested")
        self._beat_between_requests("emergency stop done")
        return rep

    def end_session(self, reason: str = "end of session") -> ExecutionReport:
        """Park the mount at the normal end of a night (or after a long idle spell). Never gated."""
        rep = ExecutionReport("end_session", "parked", reason=reason)
        p = self._safe(self._tel.park)
        self._safe_until = None
        rep.park_confirmed = bool(p.ok)
        rep.park_verified = self._parked_readback()
        rep.steps.append(f"park: {'ok' if p.ok else 'FAILED'} ({p.message})")
        self._audit({"event": "end_session", "reason": reason, "park_confirmed": rep.park_confirmed,
                     "park_verified": rep.park_verified})
        self._beat_between_requests(f"parked ({reason})")
        return rep

    def idle_until(self, jd: float) -> CommandResult:
        """Wait without moving anything (for the weather, a revisit time or the start of the night).
        Never gated. The mount stays as it is (park first with `end_session` if it should not stay unparked),
        unless it would follow the stars past one of its limits before `jd`: then it is parked first."""
        self._park_if_limit_before(jd, "before waiting")
        if self._hb is not None:                        # promise to be back when the wait ends
            try:
                wait_s = max((jd - self._tel.now_jd()) * 86400.0, 0.0)
            except Exception:
                wait_s = 0.0
            self._beat(f"waiting {wait_s:.0f} s", wait_s + self._hb.timeout_s)
        res = self._safe(lambda: self._tel.wait_until(jd))
        self._audit({"event": "idle", "until_jd": jd, "ok": res.ok})
        self._beat_between_requests("waited")
        return res

    def request_summary(self, req: ObservationRequest) -> str:
        """What an operator needs to approve a request, in plain words."""
        from asteroid_tracker_agent.pipeline.ades import jd_to_iso
        from asteroid_tracker_agent.utils import astro

        now = self._tel.now_jd()
        alt = astro.altitude_deg(req.ra_deg, req.dec_deg, max(now, req.start_jd), self.cfg.site)
        total = req.total_exposure_s()
        filters = ", ".join(sorted({e.filter_name for e in req.exposures}))
        return (f"request {req.request_id} ({req.target_id}): RA {req.ra_deg:.4f}, Dec {req.dec_deg:+.4f} "
                f"(altitude {alt:.0f} deg at the start)\n"
                f"start {jd_to_iso(req.start_jd)} UTC (in {max(0.0, (req.start_jd - now) * 1440.0):.1f} min); "
                f"{len(req.exposures)} exposures, {total:.0f} s in total, filter {filters}; "
                f"tracking {req.ra_rate_arcsec_s:+.3f}, {req.dec_rate_arcsec_s:+.3f} arcsec/s\n"
                f"reason: {req.reason or '-'}")

    # ------------------------------------------------------------------ safety-path helpers (never raise)
    @staticmethod
    def _safe(fn) -> CommandResult:
        try:
            res = fn()
        except Exception as exc:
            return CommandResult(False, f"{type(exc).__name__}: {exc}")
        return res if res is not None else CommandResult(False, "the backend returned nothing")

    @staticmethod
    def _checked(fn) -> list[Violation]:
        """Run a check; a backend that raises while being read counts as unsafe."""
        try:
            return fn()
        except Exception as exc:
            return [Violation("backend_error", f"telescope state could not be read: {type(exc).__name__}: {exc}")]

    def _park_if_limit_before(self, jd: float, when: str, report: ExecutionReport | None = None) -> None:
        """Park a mount left tracking if it would reach a limit (meridian, hour angle) before `jd`."""
        if self._safe_until is None or jd <= self._safe_until:
            return
        p = self._safe(self._tel.park)
        self._safe_until = None
        text = (f"parked {when}: following the stars, the mount would reach its meridian or hour-angle limit "
                f"before then (park {'ok' if p.ok else 'FAILED: ' + p.message})")
        if report is not None:
            report.steps.append(text)
        self._audit({"event": "limit_park", "until_jd": jd, "park_ok": p.ok})

    def _parked_readback(self) -> bool | None:
        try:
            st = self._tel.get_status()
        except Exception:
            return None
        return bool(st.parked) if st.readable else None

    def _abort_and_park(self, report: ExecutionReport, reason: str, keep_status: bool = False) -> ExecutionReport:
        a = self._safe(self._tel.abort)
        p = self._safe(self._tel.park)
        self._safe_until = None
        if keep_status:
            report.reason = f"{report.reason}; {reason}" if report.reason else reason
        else:
            report.status, report.reason = "aborted", reason
        report.park_confirmed = bool(a.ok and p.ok)
        report.park_verified = self._parked_readback()
        report.steps.append(f"ABORT: {reason}; abort ok={a.ok}, park ok={p.ok}, "
                            f"mount reports parked={report.park_verified}")
        self._audit({"event": "abort", "request_id": report.request_id, "reason": reason,
                     "park_confirmed": report.park_confirmed, "park_verified": report.park_verified})
        return report

    # ------------------------------------------------------------------ monitored commands
    def _monitored(self, fn, max_s: float, label: str = "command"):
        """Run one backend command while polling the safety state. Returns (result, problem).

        If the state turns unsafe, cannot be read, or the command runs past `max_s`, the mount is
        told to abort at once and `problem` says why; the caller then parks. Exceptions raised by the
        command itself are re-raised here (and end in abort + park in `submit`)."""
        box: dict = {}

        def run():
            try:
                box["res"] = fn()
            except BaseException as exc:
                box["exc"] = exc

        worker = threading.Thread(target=run, daemon=True)
        t0 = time.monotonic()
        self._beat(label)
        worker.start()
        while True:
            worker.join(self.cfg.monitor_poll_s)
            if not worker.is_alive():
                break
            self._beat(label)                           # the main thread is alive and watching this command
            bad = self._checked(lambda: check_safety_state(self._tel.get_safety_state(), self._tel.now_jd(),
                                                           self.cfg.max_safety_age_s))
            problem = ("unsafe while the command was running: " + "; ".join(v.message for v in bad)) if bad else \
                (f"command did not finish within {max_s:.0f} s" if time.monotonic() - t0 > max_s else None)
            if problem:
                self._safe(self._tel.abort)
                worker.join(self.cfg.monitor_poll_s)
                return None, problem
        if "exc" in box:
            raise box["exc"]
        if box.get("res") is None:
            return None, "the backend returned nothing"
        return box["res"], None

    def _command(self, report: ExecutionReport, label: str, fn, max_s: float):
        """Monitored command, retrying only transient timeouts. Returns (result, problem)."""
        res, problem = self._monitored(fn, max_s, label)
        tries = 0
        while problem is None and not res.ok and res.message.startswith("timeout") and tries < self.cfg.max_retries:
            tries += 1
            report.steps.append(f"{label}: timeout, retry {tries}/{self.cfg.max_retries}")
            res, problem = self._monitored(fn, max_s, label)
        if problem:
            report.steps.append(f"{label}: INTERRUPTED ({problem})")
        else:
            report.steps.append(f"{label}: {'ok' if res.ok else 'FAILED'} ({res.message})")
        return res, problem

    # ------------------------------------------------------------------ execution
    def _execute(self, req: ObservationRequest) -> ExecutionReport:
        rep = ExecutionReport(req.request_id, "completed")
        tel, cfg = self._tel, self.cfg

        # never early: wait for the start time, then validate again at the real execution time
        wait_s = (req.start_jd - tel.now_jd()) * 86400.0
        if wait_s > 0:
            self._park_if_limit_before(req.start_jd, "while waiting for the start time", rep)
            res, problem = self._command(rep, f"wait {wait_s:.0f} s for the start time",
                                         lambda: tel.wait_until(req.start_jd), wait_s + cfg.max_command_s)
            if problem or not res.ok:
                return self._abort_and_park(rep, problem or f"waiting failed: {res.message}")
        late = self._checked(lambda: self._validate(req, self._seen_ids - {req.request_id}))
        self._audit({"event": "revalidate", "request_id": req.request_id, "violations": [v.code for v in late]})
        if late:
            rep.status, rep.violations = "rejected", late
            rep.reason = "at execution time: " + "; ".join(v.message for v in late)
            rep.steps.append("validated again at the execution time: REJECTED before anything moved")
            if any(v.code in SAFETY_CODES for v in late):
                self._abort_and_park(rep, "unsafe at execution time", keep_status=True)
            return rep

        st = tel.get_status()
        if not st.readable:
            return self._abort_and_park(rep, "mount status unreadable")
        if st.parked:
            res, problem = self._command(rep, "unpark", tel.unpark, cfg.max_command_s)
            if problem or not res.ok:
                return self._abort_and_park(rep, problem or f"unpark failed: {res.message}")
            st = tel.get_status()
            if not st.readable:
                return self._abort_and_park(rep, "mount status unreadable after unpark")
        # aim where the target will be when the first exposure really starts
        lead_s = estimated_slew_s(st.ra_deg, st.dec_deg, req.ra_deg, req.dec_deg, cfg)
        aim_ra, aim_dec = target_position(req, tel.now_jd() + lead_s / 86400.0)
        res, problem = self._command(rep, f"slew to ({aim_ra:.4f}, {aim_dec:.4f})",
                                     lambda: tel.slew(aim_ra, aim_dec), cfg.max_slew_s)
        if problem or not res.ok:
            return self._abort_and_park(rep, problem or f"slew failed: {res.message}")
        st = tel.get_status()
        if not st.readable:
            return self._abort_and_park(rep, "mount status unreadable after slew")
        self._safe_until = None                      # tracking a new target: limits checked per exposure below
        err = float(angular_sep_arcsec(st.ra_deg, st.dec_deg, aim_ra, aim_dec))
        if err > cfg.max_pointing_error_arcsec:
            return self._abort_and_park(rep, f"pointing error {err:.0f} arcsec after slew exceeds "
                                             f"{cfg.max_pointing_error_arcsec:.0f} arcsec")
        # which way a German mount really looks, and the whole remaining sequence within the mount's limits
        now = tel.now_jd()
        ha = astro.hour_angle_deg(aim_ra, aim_dec, now, cfg.site)
        expected = expected_pointing_state(ha, cfg)
        state = st.pointing_state if cfg.mount_type == "german" else None
        if state and expected and state != expected and \
                abs(ha - cfg.flip_hour_angle_deg) > cfg.meridian_margin_deg:
            return self._abort_and_park(
                rep, f"the mount looks {state} after a slew to hour angle {ha / 15.0 * 60.0:+.0f} min, where it should "
                     f"look {expected}: its meridian-flip setting differs from flip_hour_angle_deg "
                     f"({cfg.flip_hour_angle_deg * 4.0:+.0f} min)")
        state = state or expected
        if state:
            rep.steps.append(f"pointing state: looking {state}"
                             + (" (reported by the mount)" if st.pointing_state else " (expected; not reported)"))
        bad = check_mount(req, now, sequence_end_jd(req, now, cfg), cfg, state)
        if bad:
            return self._abort_and_park(rep, "after the slew: " + "; ".join(v.message for v in bad))
        cmd = (req.ra_rate_arcsec_s, req.dec_rate_arcsec_s)
        res, problem = self._command(rep, "set tracking rates", lambda: tel.set_tracking_rates(*cmd), cfg.max_command_s)
        if problem or not res.ok:
            return self._abort_and_park(rep, problem or f"setting tracking rates failed: {res.message}")
        st = tel.get_status()
        if not st.readable or not rates_match(cmd, (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s), cfg):
            return self._abort_and_park(
                rep, "tracking-rate readback does not match the commanded rates "
                     f"(commanded {cmd[0]:.4f},{cmd[1]:.4f}; "
                     f"mount reports {st.tracking_ra_rate_arcsec_s:.4f},{st.tracking_dec_rate_arcsec_s:.4f})")
        consecutive_failures = 0
        centers: list[tuple[float, float, float]] = []          # plate-solved picture centres at these rates
        for i, e in enumerate(req.exposures, start=1):
            now = tel.now_jd()
            bad = self._checked(lambda: check_safety_state(tel.get_safety_state(), tel.now_jd(), cfg.max_safety_age_s))
            bad += check_sky_window(req, now, now + e.duration_s / 86400.0, cfg, f"exposure {i}")
            bad += check_mount(req, now, now + (e.duration_s + 5.0) / 86400.0, cfg, state, f"exposure {i}")
            bad += self._watchdog_violations()
            if bad:
                return self._abort_and_park(rep, f"before exposure {i}: " + "; ".join(v.message for v in bad))
            ex, problem = self._command(rep, f"exposure {i} ({e.duration_s:.0f} s, {e.filter_name})",
                                        lambda e=e: tel.expose(e.duration_s, e.filter_name),
                                        e.duration_s + cfg.exposure_margin_s)
            if problem:
                return self._abort_and_park(rep, f"exposure {i}: {problem}")
            rep.exposures.append(ex)
            if not ex.ok:
                return self._abort_and_park(rep, f"exposure {i} failed: {ex.message}")
            if ex.solved:
                consecutive_failures = 0
                if math.isfinite(ex.center_ra_deg) and math.isfinite(ex.center_dec_deg):
                    centers.append((ex.jd_mid, ex.center_ra_deg, ex.center_dec_deg))
                    wrong = check_tracking(centers, cmd, cfg)
                    if wrong:
                        rep.violations += wrong
                        return self._abort_and_park(rep, f"after exposure {i}: " + "; ".join(v.message for v in wrong))
            else:
                consecutive_failures += 1
                if consecutive_failures >= cfg.max_consecutive_solve_failures:
                    return self._abort_and_park(rep, f"{consecutive_failures} consecutive plate-solve failures")
        rep.reason = f"{rep.good_exposures}/{len(req.exposures)} exposures solved"
        if len(centers) >= 2:
            res = tracking_residuals(centers, cmd, cfg)
            worst = max(res, key=lambda r: r["error_arcsec"] / r["allowed_arcsec"])
            rep.steps.append(f"tracking confirmed from {len(centers)} plate-solved pictures: the centres follow the "
                             f"commanded motion to {worst['error_arcsec']:.1f} arcsec (allowed "
                             f"{worst['allowed_arcsec']:.0f})")

        # leave the mount tracking the stars, and check that it really is
        res, problem = self._command(rep, "return to sidereal tracking",
                                     lambda: tel.set_tracking_rates(0.0, 0.0), cfg.max_command_s)
        st = self._safe_status()
        if problem or not res.ok or st is None or not st.readable or \
                not rates_match((0.0, 0.0), (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s), cfg):
            self._abort_and_park(rep, "could not confirm sidereal tracking after the sequence", keep_status=True)
            return rep
        # following the stars from here on: park now if a limit is near, else remember when it would be reached
        now = tel.now_jd()
        until = tracking_safe_until(st.ra_deg, st.dec_deg, now, cfg, st.pointing_state or state)
        if (until - now) * 86400.0 < cfg.min_safe_tracking_s:
            p = self._safe(tel.park)
            self._safe_until = None
            rep.steps.append(f"parked after the sequence: following the stars, the mount would reach its meridian "
                             f"or hour-angle limit in {max(until - now, 0.0) * 1440.0:.0f} min "
                             f"(park {'ok' if p.ok else 'FAILED: ' + p.message})")
            if not p.ok:
                self._abort_and_park(rep, "could not park before the mount's limit", keep_status=True)
        else:
            self._safe_until = until
        return rep

    def _safe_status(self):
        try:
            return self._tel.get_status()
        except Exception:
            return None
