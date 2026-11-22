"""AlpacaTelescope against a stateful fake Alpaca server (offline). The same behaviour is checked against the
real ASCOM Alpaca Simulators in test_alpaca_simulator.py (opt in with --run-sim)."""
import math
import struct
import time

import numpy as np
import pytest
import requests

from asteroid_tracker_agent.interfaces.alpaca_telescope import (
    SIDEREAL_RATIO,
    AlpacaTelescope,
    ascom_to_sky_rates,
    geometric_altaz,
    icrs_to_mount,
    local_sidereal_time_deg,
    mount_to_icrs,
    parse_imagebytes,
    sky_rates_to_ascom,
)
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec

SITE = astro.Site("test site", 33.3564, -116.8650, 1712.0)


class Resp:
    def __init__(self, value=None, err=0, msg="", status=200, raw=None, content=b"", headers=None):
        self._body = raw if raw is not None else {"Value": value, "ErrorNumber": err, "ErrorMessage": msg}
        self.status_code, self.content, self.headers = status, content, headers or {"Content-Type": "application/json"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def utc_now_iso(offset_s=0.0, decimals=True):
    from astropy.time import Time
    t = Time(time.time() + offset_s, format="unix", scale="utc").isot
    return t if decimals else t.split(".")[0]


class FakeAlpaca:
    """A small stateful Alpaca server: async slews and parks take a few polls, the camera changes state,
    the filter wheel moves. `fail` maps a property/method name to an exception, an HTTP status
    ("http404"), a non-JSON body ("badjson") or an ASCOM error number."""

    def __init__(self, frame=2, site=SITE, can=None, slew_polls=2, park_polls=2, park_works=True,
                 abort_works=True, image=None, imagebytes=True, start_time="auto", fail=None, values=None,
                 first_slew_short_s=0.0):
        self.v = {
            ("telescope", "equatorialsystem"): frame, ("telescope", "sitelatitude"): site.lat_deg,
            ("telescope", "sitelongitude"): site.lon_deg, ("telescope", "siteelevation"): site.alt_m,
            ("telescope", "utcdate"): None, ("telescope", "rightascension"): 6.0,
            ("telescope", "declination"): 30.0, ("telescope", "tracking"): False, ("telescope", "atpark"): False,
            ("telescope", "trackingrate"): 0, ("telescope", "rightascensionrate"): 0.0,
            ("telescope", "declinationrate"): 0.0, ("telescope", "slewing"): False,
            ("camera", "camerastate"): 0, ("camera", "imageready"): False,
            ("camera", "canabortexposure"): True, ("camera", "canstopexposure"): True,
            ("camera", "lastexposureduration"): None, ("camera", "lastexposurestarttime"): None,
            ("filterwheel", "names"): ["Red", "Green", "Blue", "Clear"], ("filterwheel", "position"): 0,
            ("safetymonitor", "issafe"): True, ("dome", "shutterstatus"): 0,
        }
        for k in ("canpark", "canunpark", "cansettracking", "canslewasync", "cansetrightascensionrate",
                  "cansetdeclinationrate"):
            self.v[("telescope", k)] = True
        for k, val in (can or {}).items():
            self.v[("telescope", k)] = val
        for k, val in (values or {}).items():
            self.v[k] = val
        self.fail = fail or {}
        self.slew_polls, self.park_polls, self.park_works, self.abort_works = slew_polls, park_polls, park_works, abort_works
        self.image = np.arange(12, dtype=np.uint16).reshape(3, 4) if image is None else image   # [y, x]
        self.imagebytes, self.start_time = imagebytes, start_time
        self.calls, self._countdown, self._wheel_target = [], {}, None
        self.first_slew_short_s = first_slew_short_s     # the first slew lands this many seconds of RA short

    @staticmethod
    def _key(url):
        parts = url.rstrip("/").split("/")
        return parts[-3], parts[-1]

    def _failure(self, name):
        f = self.fail[name]
        if isinstance(f, Exception):
            raise f
        if f == "http404":
            return Resp(status=404)
        if f == "badjson":
            return Resp(raw=ValueError("Expecting value"))
        return Resp(err=f, msg="driver says no")

    def _tick(self, key):
        """Countdown-driven state changes (async operations finishing)."""
        if key in self._countdown:
            self._countdown[key] -= 1
            if self._countdown[key] <= 0:
                del self._countdown[key]
                {("telescope", "slewing"): lambda: self.v.__setitem__(key, False),
                 ("telescope", "atpark"): lambda: self.v.__setitem__(key, True),
                 ("camera", "imageready"): self._finish_exposure,
                 ("filterwheel", "position"): lambda: self.v.__setitem__(key, self._wheel_target)}[key]()

    def _finish_exposure(self):
        self.v[("camera", "imageready")], self.v[("camera", "camerastate")] = True, 0

    def get(self, url, params=None, timeout=None, headers=None):
        dev, name = self._key(url)
        self.calls.append(("GET", dev, name, None))
        if name in self.fail:
            return self._failure(name)
        if name == "connected":
            return Resp(self.v.get((dev, "connected"), False))
        if name == "imagearray":
            if self.imagebytes and headers and "imagebytes" in headers.get("Accept", ""):
                return Resp(content=imagebytes(self.image), headers={"Content-Type": "application/imagebytes"})
            return Resp(self.image.T.tolist())
        if (dev, name) == ("telescope", "utcdate") and self.v[(dev, name)] is None:
            return Resp(utc_now_iso())
        if (dev, name) == ("telescope", "siderealtime") and (dev, name) not in self.v:
            jd = 2440587.5 + time.time() / 86400.0
            return Resp(local_sidereal_time_deg(jd, self.v[("telescope", "sitelongitude")]) / 15.0)
        if (dev, name) not in self.v:
            return Resp(err=1024, msg=f"{name} is not implemented")      # like a driver without the property
        self._tick((dev, name))
        return Resp(self.v[(dev, name)])

    def put(self, url, data=None, timeout=None):
        dev, name = self._key(url)
        data = dict(data or {})
        self.calls.append(("PUT", dev, name, data))
        if name in self.fail:
            return self._failure(name)
        v = self.v
        if name == "connected":
            v[(dev, "connected")] = data["Connected"] == "true"
        elif name in ("slewtocoordinatesasync", "slewtocoordinates"):
            v[("telescope", "rightascension")] = float(data["RightAscension"]) - self.first_slew_short_s / 3600.0
            self.first_slew_short_s = 0.0
            v[("telescope", "declination")] = float(data["Declination"])
            v[("telescope", "slewing")] = True
            self._countdown[("telescope", "slewing")] = self.slew_polls
        elif name == "abortslew":
            if v[("telescope", "atpark")]:
                return Resp(err=1035, msg="cannot abort when parked")
            if self.abort_works:
                v[("telescope", "slewing")] = False
                self._countdown.pop(("telescope", "slewing"), None)
        elif name == "park":
            v[("telescope", "tracking")] = False
            if self.park_works:
                self._countdown[("telescope", "atpark")] = self.park_polls
        elif name == "unpark":
            v[("telescope", "atpark")] = False
        elif name == "tracking":
            v[("telescope", "tracking")] = data["Tracking"] == "true"
        elif name == "trackingrate":
            v[("telescope", "trackingrate")] = int(data["TrackingRate"])
        elif name == "rightascensionrate":
            v[("telescope", "rightascensionrate")] = float(data["RightAscensionRate"])
        elif name == "declinationrate":
            v[("telescope", "declinationrate")] = float(data["DeclinationRate"])
        elif name == "startexposure":
            v[("camera", "camerastate")], v[("camera", "imageready")] = 2, False
            self._countdown[("camera", "imageready")] = 2
            if self.start_time == "auto":
                v[("camera", "lastexposurestarttime")] = utc_now_iso(0.4)
            elif self.start_time == "whole":
                v[("camera", "lastexposurestarttime")] = utc_now_iso(0.4, decimals=False)
            v[("camera", "lastexposureduration")] = float(data["Duration"]) + 0.004
        elif name == "abortexposure":
            v[("camera", "camerastate")] = 0
            self._countdown.pop(("camera", "imageready"), None)
        elif name == "position":
            v[("filterwheel", "position")] = -1
            self._wheel_target = int(data["Position"])
            self._countdown[("filterwheel", "position")] = 1
        return Resp(None)


def imagebytes(img_yx, element=8, dtype="<u2"):
    """Encode an image the Alpaca way: header of 11 int32, then the [x][y] array, x varying slowest."""
    xy = np.ascontiguousarray(img_yx.T)
    header = struct.pack("<11i", 1, 0, 1, 2, 44, element, element, 2, xy.shape[0], xy.shape[1], 0)
    return header + xy.astype(dtype).tobytes()


def make(connect=True, **kw):
    opts = {k: kw.pop(k) for k in ("filterwheel_no", "filter_map", "fixed_filter", "safetymonitor_no", "dome_no",
                                   "image_dir", "pixel_scale_arcsec", "site", "use_mount_site",
                                   "pier_west_looks_east", "ra_rate_sign") if k in kw}
    opts.setdefault("site", SITE)
    fake = FakeAlpaca(**kw)
    tel = AlpacaTelescope(session=fake, poll_s=0.0, max_wait_s=2.0, **opts)
    if connect:
        res = tel.connect()
        assert res.ok, res.message
    return tel, fake


def puts(fake, name):
    return [c[3] for c in fake.calls if c[0] == "PUT" and c[2] == name]


# ------------------------------------------------------------------ units, frames, image format
def test_rate_conversion_round_trips_and_has_the_right_scale():
    for dec in (0.0, 30.0, 60.0):
        ra_r, dec_r = sky_rates_to_ascom(0.5, -0.2, dec)
        assert ascom_to_sky_rates(ra_r, dec_r, dec) == pytest.approx((0.5, -0.2))
    ra_r, _ = sky_rates_to_ascom(0.5, 0.0, 0.0)
    assert ra_r == pytest.approx(0.5 / 15.0 / SIDEREAL_RATIO)
    assert sky_rates_to_ascom(0.5, 0.0, 60.0)[0] == pytest.approx(2 * ra_r, rel=1e-3)   # 1/cos(60) = 2


def test_j2000_mounts_need_no_conversion_and_jnow_mounts_get_precession_and_aberration():
    jd = 2461361.79
    assert icrs_to_mount(150.0, 20.0, jd, 2) == (150.0, 20.0)
    ra, dec = icrs_to_mount(150.0, 20.0, jd, 1)
    assert 15 * 60 < float(angular_sep_arcsec(ra, dec, 150.0, 20.0)) < 30 * 60     # about 22 arcmin in 2026
    back = mount_to_icrs(ra, dec, jd, 1)
    assert float(angular_sep_arcsec(*back, 150.0, 20.0)) < 1e-3
    with pytest.raises(ValueError):
        icrs_to_mount(150.0, 20.0, jd, 4)                                             # B1950 mounts are refused


def test_imagebytes_are_decoded_with_x_varying_slowest():
    img = np.arange(12, dtype=np.uint16).reshape(3, 4)                                 # 3 rows (y), 4 columns (x)
    out = parse_imagebytes(imagebytes(img))
    assert out.shape == (3, 4) and np.array_equal(out, img)
    bad = struct.pack("<11i", 1, 1031, 1, 2, 44, 0, 0, 0, 0, 0, 0) + b"not connected"
    with pytest.raises(ValueError, match="1031"):
        parse_imagebytes(bad)


# ------------------------------------------------------------------ connect: nothing moves before the checks
def test_nothing_moves_and_the_status_is_unreadable_before_connect():
    tel, fake = make(connect=False)
    assert not tel.slew(90.0, 30.0).ok and not tel.unpark().ok and not tel.set_tracking_rates(0.01, 0).ok
    assert not tel.expose(1.0, "clear").ok
    assert tel.get_status().readable is False and tel.get_safety_state().readable is False
    assert not puts(fake, "slewtocoordinatesasync")


def test_connect_connects_every_device_and_reads_frame_site_and_capabilities():
    tel, fake = make(filterwheel_no=0, filter_map={"r": "Red", "g": "Green"}, safetymonitor_no=0, dome_no=0)
    assert {c[1] for c in fake.calls if c[0] == "PUT" and c[2] == "connected"} == \
        {"telescope", "camera", "filterwheel", "safetymonitor", "dome"}
    assert tel.capabilities["filters"] == ("r", "g") and tel.capabilities["non_sidereal_rates"]


@pytest.mark.parametrize("kw,expected", [
    ({"frame": 0}, "frame"),
    ({"frame": 4}, "frame"),
    ({"site": astro.Site("elsewhere", 51.08, -0.29, 543.0)}, "km from the configured site"),
    ({"site": astro.Site("same place, wrong height", 33.3564, -116.8650, 100.0)}, "height"),
    ({"can": {"canpark": False}}, "cannot park"),
    ({"values": {("telescope", "utcdate"): "2026-01-01T00:00:00"}}, "clock"),
    ({"values": {("telescope", "siderealtime"): 3.0}}, "sidereal time"),    # mount runs on a stale longitude
    ({"fail": {"sitelatitude": 1024}}, "site cannot be read"),
    ({"filterwheel_no": 0, "filter_map": {"r": "Rouge"}}, "not in the wheel"),
])
def test_connect_refuses_what_would_make_the_safety_checks_wrong(kw, expected):
    site_kw = {}
    if "site" in kw:                       # the fake mount is at SITE; configure a different one
        site_kw = {"site": kw.pop("site")}
    tel, _ = make(connect=False, **kw, **site_kw)
    res = tel.connect()
    assert not res.ok and expected in res.message, res.message
    assert tel.ready is False and not tel.slew(90.0, 30.0).ok


def test_without_a_configured_site_the_mount_site_is_used_only_when_asked():
    tel, _ = make(connect=False, site=None)
    assert "no observatory site" in tel.connect().message
    tel, _ = make(connect=False, site=None, use_mount_site=True)
    assert tel.connect().ok and tel.site.lat_deg == SITE.lat_deg


def test_a_device_that_will_not_connect_stops_connect():
    tel, _ = make(connect=False, fail={"connected": requests.ConnectionError("refused")})
    res = tel.connect()
    assert not res.ok and "mount: could not connect" in res.message


# ------------------------------------------------------------------ status, frames, slews
def test_slew_sends_the_mount_frame_and_status_comes_back_in_icrs():
    tel, fake = make(frame=1, slew_polls=3)
    assert tel.unpark().ok
    res = tel.slew(150.0, 20.0)
    assert res.ok, res.message
    sent = puts(fake, "slewtocoordinatesasync")[0]
    sent_ra, sent_dec = float(sent["RightAscension"]) * 15.0, float(sent["Declination"])
    assert float(angular_sep_arcsec(sent_ra, sent_dec, 150.0, 20.0)) > 15 * 60            # converted to JNow
    st = tel.get_status()
    assert st.readable and float(angular_sep_arcsec(st.ra_deg, st.dec_deg, 150.0, 20.0)) < 0.5
    assert sum(1 for c in fake.calls if c[2] == "slewing") == 3                          # polled until finished


def test_slew_switches_tracking_on_and_selects_sidereal_rate_and_refuses_when_parked():
    tel, fake = make(values={("telescope", "trackingrate"): 2})
    assert tel.slew(90.0, 30.0).ok
    assert puts(fake, "tracking")[-1]["Tracking"] == "true" and puts(fake, "trackingrate")[-1]["TrackingRate"] == "0"
    fake.v[("telescope", "atpark")] = True
    res = tel.slew(90.0, 30.0)
    assert not res.ok and "parked" in res.message and len(puts(fake, "slewtocoordinatesasync")) == 1


def test_a_slew_that_lands_off_target_is_settled_with_one_more_slew():
    """Seen on the ASCOM simulator: some slews ended up to a minute of arc behind in RA."""
    tel, fake = make(first_slew_short_s=4.0)                                          # 4 s of RA = 60 arcsec
    res = tel.slew(90.0, 30.0)
    assert res.ok and res.data["reslews"] == 1 and res.data["readback_error_arcsec"] < 0.01
    assert len(puts(fake, "slewtocoordinatesasync")) == 2
    tel, fake = make()
    assert tel.slew(90.0, 30.0).data["reslews"] == 0 and len(puts(fake, "slewtocoordinatesasync")) == 1


def test_a_slew_fails_when_the_mount_altitude_azimuth_disagree_with_the_target():
    """Independent of the RA/Dec frame: the mount's own Altitude/Azimuth must match the target's."""
    tel, fake = make()
    jd = tel.now_jd()
    alt, az = geometric_altaz(90.0, 30.0, jd, SITE)
    fake.v[("telescope", "altitude")], fake.v[("telescope", "azimuth")] = alt + 0.02, az   # refraction-sized: fine
    res = tel.slew(90.0, 30.0)
    assert res.ok and res.data["altaz_error_arcmin"] < 2.0
    fake.v[("telescope", "altitude")], fake.v[("telescope", "azimuth")] = alt - 30.0, (az + 90.0) % 360.0
    res = tel.slew(90.0, 30.0)
    assert not res.ok and "wrong site, clock or coordinate frame" in res.message


def test_geometric_altaz_agrees_with_the_low_precision_safety_formula():
    jd = 2461361.79
    alt, _ = geometric_altaz(150.0, 20.0, jd, SITE)
    assert alt == pytest.approx(astro.altitude_deg(150.0, 20.0, jd, SITE), abs=0.05)


def test_a_missing_value_makes_the_status_unreadable_instead_of_raising():
    tel, fake = make()
    fake.v[("telescope", "declination")] = None
    st = tel.get_status()
    assert st.readable is False and math.isnan(st.ra_deg)


@pytest.mark.parametrize("mode, side, west_looks_east, mount, state", [
    (2, 1, True, "german", "east"),        # ASCOM pierWest: through the pole, looking east
    (2, 0, True, "german", "west"),        # pierEast: looking west
    (2, 1, False, "german", "west"),       # a mount whose SideOfPier is the other way round (configurable)
    (2, -1, True, "german", None),         # pierUnknown
    (2, None, True, "german", None),       # SideOfPier not implemented
    (0, 1, True, "altaz", None),           # only German mounts have a pointing state
    (None, 1, True, None, None),           # AlignmentMode unreadable: no mount type claimed
])
def test_the_mount_type_and_pointing_state_are_read_for_the_safety_layer(mode, side, west_looks_east, mount, state):
    values = {k: v for k, v in ((("telescope", "alignmentmode"), mode), (("telescope", "sideofpier"), side))
              if v is not None}
    tel, _ = make(values=values, pier_west_looks_east=west_looks_east)
    assert tel.capabilities.get("mount_type") == mount
    st = tel.get_status()
    assert st.readable and st.pointing_state == state


def test_rates_need_the_capability_and_read_back_in_sky_units():
    tel, fake = make(values={("telescope", "declination"): 60.0})
    assert tel.unpark().ok and tel.set_tracking_rates(1.0, -0.25).ok
    assert float(puts(fake, "rightascensionrate")[0]["RightAscensionRate"]) == \
        pytest.approx(sky_rates_to_ascom(1.0, -0.25, 60.0)[0], rel=1e-6)
    st = tel.get_status()
    assert (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s) == pytest.approx((1.0, -0.25), rel=1e-6)
    tel, _ = make(can={"cansetrightascensionrate": False})
    assert "cannot set rate offsets" in tel.set_tracking_rates(0.01, 0.0).message
    assert tel.set_tracking_rates(0.0, 0.0).ok                                            # sidereal needs no offsets


def test_a_mount_with_the_opposite_ra_rate_convention_can_be_configured():
    """ra_rate_sign=-1 sends the RA offset with the other sign and reads it back the same way, so the readback
    still matches; whether the mount really moves the right way only the plate-solved pictures can tell."""
    tel, fake = make(values={("telescope", "declination"): 60.0}, ra_rate_sign=-1)
    assert tel.unpark().ok and tel.set_tracking_rates(1.0, -0.25).ok
    assert float(puts(fake, "rightascensionrate")[0]["RightAscensionRate"]) == \
        pytest.approx(-sky_rates_to_ascom(1.0, -0.25, 60.0)[0], rel=1e-6)
    assert float(puts(fake, "declinationrate")[0]["DeclinationRate"]) == pytest.approx(-0.25)
    st = tel.get_status()
    assert (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s) == pytest.approx((1.0, -0.25), rel=1e-6)
    with pytest.raises(ValueError):
        AlpacaTelescope(ra_rate_sign=0)


# ------------------------------------------------------------------ error labels (only network trouble is "timeout")
@pytest.mark.parametrize("failure,label", [
    (requests.ConnectTimeout("slow"), "timeout:"),
    (requests.ConnectionError("refused"), "timeout:"),
    ("http404", "http error"),
    ("badjson", "bad response"),
    (1035, "driver error 1035 (invalid operation)"),
    (1032, "driver error 1032 (parked)"),
    (1281, "driver error 1281 (driver-specific)"),
])
def test_failures_are_labelled_so_only_network_trouble_is_retried(failure, label):
    tel, _ = make(fail={"slewtocoordinatesasync": failure})
    res = tel.slew(90.0, 30.0)
    assert not res.ok and res.message.startswith(label), res.message


# ------------------------------------------------------------------ park and abort: confirmed, never masked
def test_park_waits_for_atpark_and_is_ok_only_when_confirmed():
    tel, fake = make(park_polls=3)
    res = tel.park()
    assert res.ok and "confirmed" in res.message and fake.v[("telescope", "atpark")] is True
    assert puts(fake, "tracking")[-1]["Tracking"] == "false"
    n = len(puts(fake, "park"))
    assert tel.park().ok and len(puts(fake, "park")) == n                                 # already parked: no command


def test_a_park_that_never_completes_is_retried_then_raises_an_alarm():
    tel, fake = make(park_works=False)
    res = tel.park()
    assert not res.ok and res.message.startswith("ALARM") and len(puts(fake, "park")) == 2


def test_abort_is_not_ok_when_the_mount_keeps_slewing_even_if_the_camera_stopped():
    tel, fake = make(abort_works=False, slew_polls=10**12)                             # the slew never ends
    assert tel.unpark().ok
    fake.put(f"{tel.t}/slewtocoordinatesasync", {"RightAscension": "1.0", "Declination": "10.0"})
    res = tel.abort()
    assert not res.ok and "NOT confirmed stopped" in res.message


def test_abort_when_parked_skips_abortslew_and_stops_a_running_exposure():
    tel, fake = make()
    fake.v[("telescope", "atpark")], fake.v[("camera", "camerastate")] = True, 2
    res = tel.abort()
    assert res.ok and "nothing to abort" in res.message and not puts(fake, "abortslew")
    assert puts(fake, "abortexposure") and fake.v[("camera", "camerastate")] == 0


# ------------------------------------------------------------------ camera
def test_without_a_filter_wheel_only_the_fixed_filter_is_accepted():
    tel, fake = make(fixed_filter="clear")
    assert tel.capabilities["filters"] == ("clear",)
    res = tel.expose(1.0, "r")
    assert not res.ok and "no filter wheel" in res.message and not puts(fake, "startexposure")
    assert tel.expose(1.0, "clear").ok


def test_the_filter_is_really_selected_on_the_wheel():
    tel, fake = make(filterwheel_no=0, filter_map={"g": "Green"})
    res = tel.expose(1.0, "g")
    assert res.ok and res.filter_name == "g" and puts(fake, "position")[-1]["Position"] == "1"
    assert fake.v[("filterwheel", "position")] == 1
    assert "not in the wheel" in tel.expose(1.0, "r").message


def test_exposure_time_comes_from_the_camera_and_whole_seconds_are_flagged():
    tel, _ = make()
    before = tel.now_jd()
    res = tel.expose(2.0, "clear")
    assert res.ok and "timing: camera)" in res.message
    assert (res.jd_start - before) * 86400 == pytest.approx(0.4, abs=0.2) and res.duration_s == pytest.approx(2.004)
    tel, _ = make(start_time="whole")
    assert "whole seconds only" in tel.expose(2.0, "clear").message
    tel, _ = make(start_time=None)
    assert "computer clock" in tel.expose(2.0, "clear").message


def test_a_busy_camera_is_not_asked_to_start_another_exposure():
    tel, fake = make(values={("camera", "camerastate"): 3})
    res = tel.expose(1.0, "clear")
    assert not res.ok and "not idle" in res.message and not puts(fake, "startexposure")


@pytest.mark.parametrize("use_imagebytes", [True, False])
def test_pictures_are_downloaded_and_saved_with_time_filter_and_pointing(tmp_path, use_imagebytes):
    from astropy.io import fits

    img = (np.arange(20 * 30) % 251).astype(np.uint16).reshape(20, 30)
    tel, _ = make(imagebytes=use_imagebytes, image=img, image_dir=tmp_path, pixel_scale_arcsec=1.5)
    assert tel.unpark().ok and tel.slew(90.0, 30.0).ok
    res = tel.expose(1.0, "clear")
    assert res.ok and res.image_path
    data, h = fits.getdata(res.image_path), fits.getheader(res.image_path)
    assert np.array_equal(data, img)
    assert h["EXPTIME"] == pytest.approx(1.004) and h["FILTER"] == "clear" and h["TIMESRC"] == "camera"
    assert h["CTYPE1"] == "RA---TAN" and h["CRVAL1"] == pytest.approx(90.0, abs=1e-6) and h["CRPIX1"] == 15.5


def test_saved_pictures_open_in_the_imaging_chain(tmp_path):
    from asteroid_tracker_agent.imaging.frames import read_fits

    tel, _ = make(image_dir=tmp_path, pixel_scale_arcsec=1.5)
    assert tel.unpark().ok and tel.slew(90.0, 30.0).ok
    f = read_fits(tel.expose(1.0, "clear").image_path)
    assert f.exptime_s == pytest.approx(1.004) and f.band == "clear"
    assert abs(np.sqrt(abs(np.linalg.det(f.cd))) - 1.5) < 1e-9 and f.cd[0, 0] < 0           # east to the left


# ------------------------------------------------------------------ safety state
def test_safety_state_needs_a_safety_monitor_and_reads_weather_and_roof():
    tel, _ = make()
    assert tel.get_safety_state().readable is False                                      # no monitor: unsafe
    tel, fake = make(safetymonitor_no=0)
    s = tel.get_safety_state()
    assert s.readable and s.weather_ok and s.roof_open and s.safe_to_observe              # no dome: no roof
    fake.v[("safetymonitor", "issafe")] = False
    assert tel.get_safety_state().safe_to_observe is False
    tel, fake = make(safetymonitor_no=0, dome_no=0)
    fake.v[("dome", "shutterstatus")] = 1                                                 # closed
    s = tel.get_safety_state()
    assert s.readable and not s.roof_open and not s.safe_to_observe
    fake.v[("safetymonitor", "issafe")] = None
    assert tel.get_safety_state().readable is False


def test_it_satisfies_the_telescope_interface():
    from asteroid_tracker_agent.interfaces.telescope import TelescopeInterface
    tel, _ = make()
    assert isinstance(tel, TelescopeInterface)
