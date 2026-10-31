import math

import pytest
import requests

from asteroid_tracker_agent.interfaces.alpaca_telescope import (
    SIDEREAL_RATIO,
    AlpacaTelescope,
    ascom_to_sky_rates,
    sky_rates_to_ascom,
)


class Resp:
    def __init__(self, value=None, err=0, msg=""):
        self._body = {"Value": value, "ErrorNumber": err, "ErrorMessage": msg}

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


class FakeAlpaca:
    """Answers GET/PUT like a tiny Alpaca server and records every call."""

    def __init__(self, values=None, fail=None, slewing_polls=2, image_polls=1):
        self.values = {"rightascension": 6.0, "declination": 30.0, "tracking": True, "atpark": False,
                       "rightascensionrate": 0.0, "declinationrate": 0.0, **(values or {})}
        self.fail = fail or {}
        self.calls = []
        self.slewing_polls, self.image_polls = slewing_polls, image_polls

    def _name(self, url):
        return url.rstrip("/").split("/")[-1]

    def get(self, url, params=None, timeout=None):
        name = self._name(url)
        self.calls.append(("GET", name, None))
        if name in self.fail:
            raise self.fail[name]
        if name == "slewing":
            self.slewing_polls -= 1
            return Resp(self.slewing_polls > 0)
        if name == "imageready":
            self.image_polls -= 1
            return Resp(self.image_polls <= 0)
        return Resp(self.values[name])

    def put(self, url, data=None, timeout=None):
        name = self._name(url)
        self.calls.append(("PUT", name, dict(data or {})))
        if name in self.fail:
            if isinstance(self.fail[name], Exception):
                raise self.fail[name]
            return Resp(err=self.fail[name], msg="driver says no")
        return Resp(None)


def make(**kw):
    fake = FakeAlpaca(**kw)
    return AlpacaTelescope(session=fake, poll_s=0.0, max_wait_s=5.0), fake


def puts(fake, name):
    return [c[2] for c in fake.calls if c[0] == "PUT" and c[1] == name]


def test_rate_conversion_round_trips_and_has_the_right_scale():
    for dec in (0.0, 30.0, 60.0):
        east, north = 0.5, -0.2
        ra_r, dec_r = sky_rates_to_ascom(east, north, dec)
        e2, n2 = ascom_to_sky_rates(ra_r, dec_r, dec)
        assert e2 == pytest.approx(east) and n2 == pytest.approx(north)
    # at the equator 0.5 arcsec/s east is 0.0333 RA-seconds/s of time, a hair under per sidereal second
    ra_r, _ = sky_rates_to_ascom(0.5, 0.0, 0.0)
    assert ra_r == pytest.approx(0.5 / 15.0 / SIDEREAL_RATIO)
    assert sky_rates_to_ascom(0.5, 0.0, 60.0)[0] == pytest.approx(2 * ra_r, rel=1e-3)  # 1/cos(60) = 2


def test_status_converts_hours_to_degrees_and_reads_rates():
    tel, fake = make(values={"rightascension": 6.0, "declination": 0.0, "rightascensionrate": 0.0333333})
    st = tel.get_status()
    assert st.readable and st.ra_deg == pytest.approx(90.0) and st.dec_deg == 0.0
    assert st.tracking_on and not st.parked
    assert st.tracking_ra_rate_arcsec_s == pytest.approx(0.0333333 * SIDEREAL_RATIO * 15.0)


def test_unreadable_status_when_the_driver_is_unreachable():
    tel, _ = make(fail={"rightascension": requests.ConnectionError("down")})
    st = tel.get_status()
    assert st.readable is False and math.isnan(st.ra_deg)


def test_slew_sends_hours_and_degrees_then_waits_for_the_mount():
    tel, fake = make(slewing_polls=3)
    res = tel.slew(90.0, 30.0)
    assert res.ok
    sent = puts(fake, "slewtocoordinatesasync")[0]
    assert float(sent["RightAscension"]) == pytest.approx(6.0) and float(sent["Declination"]) == pytest.approx(30.0)
    assert sum(1 for c in fake.calls if c[1] == "slewing") == 3  # polled until finished


def test_driver_errors_become_failed_results_not_exceptions():
    tel, _ = make(fail={"slewtocoordinatesasync": 1035})
    res = tel.slew(90.0, 30.0)
    assert not res.ok and "driver error 1035" in res.message and "driver says no" in res.message


def test_network_errors_are_reported_as_timeouts_so_the_safety_layer_may_retry():
    tel, _ = make(fail={"slewtocoordinatesasync": requests.ConnectTimeout("slow")})
    res = tel.slew(90.0, 30.0)
    assert not res.ok and res.message.startswith("timeout")


def test_set_tracking_rates_uses_the_current_declination_and_converts_units():
    tel, fake = make(values={"declination": 60.0})
    assert tel.set_tracking_rates(1.0, -0.25).ok
    ra_put = float(puts(fake, "rightascensionrate")[0]["RightAscensionRate"])
    dec_put = float(puts(fake, "declinationrate")[0]["DeclinationRate"])
    assert ra_put == pytest.approx(sky_rates_to_ascom(1.0, -0.25, 60.0)[0], rel=1e-6)
    assert dec_put == pytest.approx(-0.25)


def test_expose_starts_waits_and_reports_unsolved_because_alpaca_has_no_solver():
    tel, fake = make(image_polls=3)
    res = tel.expose(30.0, "r")
    assert res.ok and res.solved is False and "plate solving not implemented" in res.message
    assert puts(fake, "startexposure")[0]["Duration"] == "30.000"
    assert sum(1 for c in fake.calls if c[1] == "imageready") == 3


def test_abort_and_park_issue_every_stop_command_and_succeed_if_either_stop_works():
    tel, fake = make(fail={"abortexposure": 1025})
    a = tel.abort()
    assert a.ok  # abortslew worked even though the camera refused
    assert [c[1] for c in fake.calls if c[0] == "PUT"] == ["abortslew", "abortexposure"]
    p = tel.park()
    assert p.ok and [c[1] for c in fake.calls if c[0] == "PUT"][-2:] == ["tracking", "park"]
    assert puts(fake, "tracking")[-1]["Tracking"] == "false"


def test_safety_state_is_unreadable_without_a_safety_monitor_so_it_fails_closed():
    tel, _ = make()
    assert tel.get_safety_state().readable is False


def test_it_satisfies_the_telescope_interface():
    from asteroid_tracker_agent.interfaces.telescope import TelescopeInterface
    tel, _ = make()
    assert isinstance(tel, TelescopeInterface)
