"""Picture-to-measurement chain on synthetic pictures with known answers."""
import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.imaging import astrometry, detect, pipeline, synth
from asteroid_tracker_agent.imaging.frames import Frame, cd_matrix, read_fits, write_fits
from asteroid_tracker_agent.imaging.projection import radec_to_std, std_to_radec
from asteroid_tracker_agent.pipeline import ades
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, sky_offsets_arcsec

JD0 = 2461330.6
CFG = synth.SynthConfig()
FAST = synth.Mover("FAST", 150.02, 20.01, JD0, 0.30, -0.10, 17.5)          # ~7.6 deg/day, streaked
SLOW = synth.Mover("SLOW", 149.98, 19.99, JD0, 0.012, 0.004, 18.5)         # ~0.3 deg/day, main belt
FAINT = synth.Mover("FAINT", 150.03, 19.97, JD0, -0.05, 0.02, 19.6)


@pytest.fixture(scope="module")
def seq():
    return synth.make_sequence(150.0, 20.0, JD0, movers=(FAST, SLOW, FAINT), cfg=CFG)


@pytest.fixture(scope="module")
def result(seq):
    return pipeline.process_sequence(seq.frames, seq.catalog)


def match_tracks(result, truth):
    """track_id -> (name, per-detection errors in arcsec)."""
    out = {}
    for tid, g in result.tracklets.groupby("track_id"):
        best = None
        for name, tg in truth.groupby("name"):
            m = g.merge(tg, on="frame", suffixes=("", "_t"))
            if len(m):
                err = angular_sep_arcsec(m["ra"], m["dec"], m["ra_t"], m["dec_t"])
                if best is None or err.mean() < best[1].mean():
                    best = (name, err)
        out[tid] = best
    return out


# ------------------------------------------------------------------ geometry and files
def test_gnomonic_projection_round_trips_and_matches_small_angles():
    ra, dec = np.array([150.0, 150.2, 149.7]), np.array([20.0, 20.1, 19.6])
    xi, eta = radec_to_std(ra, dec, 150.0, 20.0)
    ra2, dec2 = std_to_radec(xi, eta, 150.0, 20.0)
    assert np.allclose(ra2, ra, atol=1e-10) and np.allclose(dec2, dec, atol=1e-10)
    sx, sy = sky_offsets_arcsec(150.001, 20.001, 150.0, 20.0)
    gx, gy = radec_to_std(150.001, 20.001, 150.0, 20.0)
    assert abs(gx - sx) < 0.01 and abs(gy - sy) < 0.01


def test_fits_round_trip_keeps_time_exposure_and_pointing(tmp_path):
    f = Frame(np.random.default_rng(0).normal(100, 5, (40, 50)), JD0, 45.0, 150.0, 20.0, cd_matrix(1.2, 10.0), band="g")
    write_fits(f, tmp_path / "a.fits")
    g = read_fits(tmp_path / "a.fits")
    assert abs(g.jd_start - f.jd_start) * 86400 < 0.01 and g.exptime_s == 45.0 and g.band == "g"
    assert np.allclose(g.cd, f.cd, atol=1e-9) and g.crpix == f.crpix
    assert np.allclose(g.guess_pixel_to_radec(7.0, 31.0), f.guess_pixel_to_radec(7.0, 31.0), atol=1e-9)
    assert g.jd_mid == pytest.approx(f.jd_start + 22.5 / 86400.0)


def test_fits_without_pointing_is_refused_with_a_clear_message(tmp_path):
    from astropy.io import fits
    fits.PrimaryHDU(np.zeros((10, 10), np.float32)).writeto(tmp_path / "raw.fits")
    with pytest.raises(ValueError, match="plate-solve"):
        read_fits(tmp_path / "raw.fits")


# ------------------------------------------------------------------ detection
def test_detection_finds_stars_precisely_and_flags_hot_pixels(seq):
    f = seq.frames[0]
    src = detect.detect(f.data, CFG.fwhm_arcsec / CFG.scale_arcsec)
    for hx, hy in seq.hot_pixels:
        near = src[np.hypot(src.x - hx, src.y - hy) < 1.5]
        assert near.empty or near.sharp.all()                  # never a usable source
    # bright catalogue stars: centroid error well under a tenth of a pixel
    sol = astrometry.solve(f, src, seq.catalog)
    px, py = sol.radec_to_pixel(seq.catalog.ra.to_numpy(), seq.catalog.dec.to_numpy())
    bright = (seq.catalog.mag < 19.0).to_numpy() & (px > 20) & (px < 680) & (py > 20) & (py < 680)
    errs = [np.hypot(src.x - x, src.y - y).min() for x, y in zip(px[bright], py[bright], strict=True)]
    assert len(errs) >= 4 and np.median(errs) < 0.1


def test_moving_object_is_measured_at_its_mid_exposure_position(seq):
    f = seq.frames[0]
    src = detect.detect(f.data, CFG.fwhm_arcsec / CFG.scale_arcsec)
    t = seq.truth[(seq.truth.frame == 0) & (seq.truth.name == "FAST")].iloc[0]
    d = np.hypot(src.x - t.x, src.y - t.y)
    assert d.min() < 0.2 and bool(src.streak[d.idxmin()])     # a streak, centred on mid-exposure


# ------------------------------------------------------------------ astrometry
def test_plate_solution_corrects_a_wrong_header_pointing(seq):
    f = seq.frames[2]
    src = detect.detect(f.data, CFG.fwhm_arcsec / CFG.scale_arcsec)
    sol = astrometry.solve(f, src, seq.catalog)
    assert sol.n_stars > 50 and sol.rms_arcsec < 0.2
    assert sol.scale_arcsec == pytest.approx(CFG.scale_arcsec, rel=1e-3)
    t = seq.truth[(seq.truth.frame == 2) & (seq.truth.name == "SLOW")].iloc[0]
    d = np.hypot(src.x - t.x, src.y - t.y)
    i = d.idxmin()
    ra, dec = sol.pixel_to_radec(src.x[i], src.y[i])
    gra, gdec = f.guess_pixel_to_radec(src.x[i], src.y[i])
    assert angular_sep_arcsec(ra, dec, t.ra, t.dec) < 0.3                  # fitted: sub-arcsecond
    assert angular_sep_arcsec(gra, gdec, t.ra, t.dec) > 10                 # the header alone: far off
    assert sol.zero_point == pytest.approx(CFG.zero_point + 2.5 * np.log10(60.0), abs=0.1)


def test_wrong_catalogue_fails_cleanly_instead_of_inventing_a_solution(seq):
    f = seq.frames[0]
    src = detect.detect(f.data, CFG.fwhm_arcsec / CFG.scale_arcsec)
    other = seq.catalog.assign(ra=seq.catalog.ra + 1.0)                   # a field one degree away
    with pytest.raises(astrometry.SolveError):
        astrometry.solve(f, src, other)


# ------------------------------------------------------------------ the whole chain
def test_every_mover_is_found_with_sub_arcsecond_positions_and_correct_rates(seq, result):
    assert result.problems == []
    tracks = match_tracks(result, seq.truth)
    assert sorted(name for name, _ in tracks.values()) == ["FAINT", "FAST", "SLOW"]   # no extra tracklets
    for tid, (name, err) in tracks.items():
        g = result.tracklets[result.tracklets.track_id == tid]
        mv = {"FAST": FAST, "SLOW": SLOW, "FAINT": FAINT}[name]
        assert len(g) == 5
        assert err.max() < (0.35 if name == "FAINT" else 0.25), (name, err)
        assert g.rate_arcsec_s.iloc[0] == pytest.approx(np.hypot(mv.rate_east, mv.rate_north), rel=0.03)
        assert g.mag.mean() == pytest.approx(mv.mag, abs=0.15)


def test_a_field_without_movers_gives_no_tracklets_despite_hot_pixels_and_cosmic_rays():
    for seed in (1, 2, 3):
        s = synth.make_sequence(210.0, -5.0, JD0, cfg=synth.SynthConfig(seed=seed, cosmic_rays_per_frame=8))
        r = pipeline.process_sequence(s.frames, s.catalog)
        assert r.tracklets.empty, (seed, r.tracklets)


def test_a_slow_main_belt_asteroid_is_not_mistaken_for_a_star():
    mb = synth.Mover("MB", 80.01, 25.0, JD0, 0.0104, 0.0, 18.0)          # 0.25 deg/day: 1.25 arcsec per 2 min
    s = synth.make_sequence(80.0, 25.0, JD0, movers=(mb,), cfg=synth.SynthConfig(seed=4))
    r = pipeline.process_sequence(s.frames, s.catalog)
    assert r.tracklets.track_id.nunique() == 1 and len(r.tracklets) >= 4
    assert r.tracklets.rate_arcsec_s.iloc[0] == pytest.approx(0.0104, rel=0.1)


def test_a_picture_that_cannot_be_solved_is_skipped_and_reported(seq):
    frames = list(seq.frames)
    blank = Frame(np.random.default_rng(9).normal(300, 17, frames[1].data.shape), frames[1].jd_start,
                  frames[1].exptime_s, frames[1].ra0, frames[1].dec0, frames[1].cd, name="cloudy")
    frames[1] = blank
    r = pipeline.process_sequence(frames, seq.catalog)
    assert r.solutions[1] is None and any("cloudy" in p for p in r.problems)
    assert r.tracklets.track_id.nunique() == 3 and set(r.tracklets.frame) == {0, 2, 3, 4}


# ------------------------------------------------------------------ outputs
def test_outputs_use_mid_exposure_times_and_pass_the_ades_checks(seq, result, tmp_path):
    info = pipeline.write_outputs(result, tmp_path)
    assert info["tracklets"] == 3 and info["measurements"] == 15 and info["ades_problems"] == []
    table = pd.read_csv(tmp_path / "measurements.csv")
    assert set(table.columns) >= {"obs_time_utc", "ra_deg", "dec_deg", "sigma_arcsec", "mag", "rate_deg_per_day"}
    mids = {ades.jd_to_iso(f.jd_mid) for f in seq.frames}
    assert set(table.obs_time_utc) <= mids                                  # times are mid-exposure
    psv = (tmp_path / "report.psv").read_text(encoding="utf-8")
    assert "TEST FILE" in psv and "|Gaia3" in psv.replace(" ", "")


def test_no_tracklets_still_writes_valid_empty_outputs(tmp_path):
    empty = pipeline.SequenceResult([], pd.DataFrame(), pd.DataFrame(), ["nothing solved"])
    info = pipeline.write_outputs(empty, tmp_path)
    assert info["measurements"] == 0 and (tmp_path / "problems.txt").read_text(encoding="utf-8").strip() == "nothing solved"
