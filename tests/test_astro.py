import numpy as np
import pytest

from asteroid_tracker_agent.utils import astro


def astropy_altitude(ra, dec, jd, site):
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    loc = EarthLocation(lat=site.lat_deg * u.deg, lon=site.lon_deg * u.deg, height=site.alt_m * u.m)
    c = SkyCoord(ra * u.deg, dec * u.deg).transform_to(AltAz(obstime=Time(jd, format="jd"), location=loc))
    return float(c.alt.deg)


@pytest.mark.parametrize("ra,dec,jd", [(10.0, 20.0, 2459000.3), (150.0, -10.0, 2459000.9),
                                       (250.0, 60.0, 2459123.1), (330.0, 5.0, 2458800.6)])
def test_altitude_matches_astropy_within_two_arcminutes(ra, dec, jd):
    # 2020-2021 dates: inside astropy's bundled IERS range, so no download is needed
    ours = astro.altitude_deg(ra, dec, jd)
    ref = astropy_altitude(ra, dec, jd, astro.PALOMAR)
    assert ours == pytest.approx(ref, abs=0.03)  # nutation/UT1-level differences only (< 2 arcmin)


def test_a_circumpolar_star_never_sets_and_the_mean_pole_altitude_is_the_latitude():
    # The J2000 pole is ~0.36 deg from the pole of date in 2026, so the altitude wobbles by a few
    # tenths of a degree around the latitude; it never drops anywhere near the horizon.
    alts = [astro.altitude_deg(0.0, 89.99, 2460000.0 + h / 24) for h in range(24)]
    assert max(alts) - min(alts) < 0.8
    assert np.mean(alts) == pytest.approx(astro.PALOMAR.lat_deg, abs=0.1)


def test_sun_altitude_day_and_night():
    # 2026-10-20 20:00 UT is 13:00 local at Palomar (daytime); 2026-10-21 07:00 UT is midnight local
    day = astro.sun_altitude_deg(2461329.5 + 20 / 24)
    night = astro.sun_altitude_deg(2461330.5 + 7 / 24)
    assert day > 20 and night < -30


def test_sun_position_known_equinox_and_solstice():
    ra, dec = astro.sun_radec_deg(2458198.0)  # ~ 2018-03-20 (equinox): dec near 0
    assert abs(dec) < 1.0
    ra, dec = astro.sun_radec_deg(2458290.0)  # ~ 2018-06-21 (solstice): dec near +23.4
    assert dec == pytest.approx(23.4, abs=0.3)


def test_moon_separation_is_sane_and_cached():
    mra, mdec = astro.moon_radec_deg(2461330.6)
    assert 0 <= mra < 360 and -30 < mdec < 30  # the Moon stays near the ecliptic
    assert astro.moon_separation_deg(mra, mdec, 2461330.6) == pytest.approx(0.0, abs=0.01)
    far = astro.moon_separation_deg((mra + 180) % 360, -mdec, 2461330.6)
    assert far == pytest.approx(180.0, abs=0.1)
    assert astro.moon_radec_deg(2461330.6) == astro.moon_radec_deg(2461330.6)


def test_the_moon_goes_round_the_sky_once_a_month():
    """Regression (found 2026-11-21): converting the Moon to ICRS put it at the anti-solar point every day.
    Seen from the Earth it gains about 12.2 deg a day on the Sun and runs from new (near the Sun) to full."""
    days = np.arange(0.0, 30.0, 0.5)
    lead, seps = [], []
    for d in days:
        jd = 2461330.6 + d
        mra, mdec = astro.moon_radec_deg(jd)
        sra, sdec = astro.sun_radec_deg(jd)
        lead.append((mra - sra) % 360.0)
        seps.append(astro.separation_deg(mra, mdec, sra, sdec))
    gain = np.diff(np.unwrap(np.radians(lead))) / np.radians(1.0) / 0.5          # deg per day
    assert 10.0 < gain.mean() < 14.5
    assert min(seps) < 25.0 and max(seps) > 155.0


def test_moon_matches_astropy_geocentric_position():
    from astropy.coordinates import get_body
    from astropy.time import Time

    for jd in (2461330.6, 2461340.1, 2461351.9):
        m = get_body("moon", Time(jd, format="jd"))
        assert astro.separation_deg(*astro.moon_radec_deg(jd), m.ra.deg, m.dec.deg) < 0.1


def test_separation_wraps_and_is_symmetric():
    assert astro.separation_deg(359.5, 0, 0.5, 0) == pytest.approx(1.0, abs=1e-9)
    assert astro.separation_deg(10, 20, 30, -5) == pytest.approx(astro.separation_deg(30, -5, 10, 20))
    assert np.isclose(astro.separation_deg(0, 0, 0, 90), 90.0)


def test_precession_size_and_direction():
    ra, dec = astro.precess_j2000_to_date(0.0, 0.0, 2451545.0)
    assert (ra, dec) == pytest.approx((0.0, 0.0), abs=1e-9)  # no change at J2000 itself
    ra, dec = astro.precess_j2000_to_date(0.0, 0.0, 2451545.0 + 26 * 365.25)
    assert ra == pytest.approx(26 * 0.012812, abs=1e-4) and dec == pytest.approx(26 * 0.005567, abs=1e-4)
