import numpy as np
from astropy.io import fits

from asteroid_tracker_agent.utils import fits_viewer


def _plain(path):
    fits.PrimaryHDU(np.random.default_rng(0).normal(100, 5, (64, 64)).astype("float32")).writeto(path)


def _compressed(path):
    data = np.random.default_rng(1).integers(0, 1000, (32, 32)).astype("int16")  # integers compress losslessly
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data)]).writeto(path)
    return data


def test_lists_plain_and_compressed(tmp_path):
    _plain(tmp_path / "a.fits")
    _compressed(tmp_path / "b_scimrefdiffimg.fits.fz")
    (tmp_path / "ignore.txt").write_text("x")
    names = [p.name for p in fits_viewer.list_fits_files(tmp_path)]
    assert names == ["a.fits", "b_scimrefdiffimg.fits.fz"]


def test_first_image_hdu_finds_extension_one_for_compressed(tmp_path):
    data = _compressed(tmp_path / "d.fits.fz")
    with fits.open(tmp_path / "d.fits.fz") as hdul:
        hdu = fits_viewer.first_image_hdu(hdul)
        assert hdu is hdul[1]
        assert np.array_equal(hdu.data, data)


def test_first_image_hdu_uses_primary_when_it_has_data(tmp_path):
    _plain(tmp_path / "p.fits")
    with fits.open(tmp_path / "p.fits") as hdul:
        assert fits_viewer.first_image_hdu(hdul) is hdul[0]


def test_first_image_hdu_none_for_empty_file(tmp_path):
    fits.HDUList([fits.PrimaryHDU()]).writeto(tmp_path / "e.fits")
    with fits.open(tmp_path / "e.fits") as hdul:
        assert fits_viewer.first_image_hdu(hdul) is None


def test_visualize_saves_png_for_compressed_file(tmp_path):
    _compressed(tmp_path / "x_scimrefdiffimg.fits.fz")
    out = tmp_path / "out"
    fits_viewer.visualize_fits(tmp_path / "x_scimrefdiffimg.fits.fz", save=True, output_dir=out)
    assert (out / "x_scimrefdiffimg.png").exists()
