"""Regression tests using synthetic FITS cubes."""
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from alma_unified import C_KMS, read_cube


def write_cube(tmp_path, ctype, unit, start, step, rest=None):
    cube = np.arange(48, dtype=np.float32).reshape(3, 4, 4)
    hdr = fits.Header({
        "CTYPE3": ctype, "CUNIT3": unit, "CRVAL3": start,
        "CRPIX3": 1.0, "CDELT3": step, "CDELT1": -0.001,
        "BMAJ": 0.002, "BMIN": 0.001,
    })
    if rest:
        hdr[rest[0]] = rest[1]
    path = tmp_path / "synthetic.fits"
    fits.writeto(path, cube, hdr)
    return path, cube


@pytest.mark.parametrize("unit,start,step", [("m/s", 2000., -1000.), ("km/s", 2., -1.)])
def test_velocity_without_rest_frequency(tmp_path, unit, start, step):
    path, cube = write_cube(tmp_path, "VRAD", unit, start, step)
    actual, velocity, _, pix, beam = read_cube(path, 4)
    np.testing.assert_array_equal(actual, cube[::-1])
    np.testing.assert_allclose(velocity, [0, 1, 2])
    assert actual.dtype == np.float32
    assert pix == pytest.approx(3.6)
    assert beam == pytest.approx((7.2, 3.6))


@pytest.mark.parametrize("key", ["RESTFRQ", "RESTFREQ"])
def test_frequency_conversion(tmp_path, key):
    path, cube = write_cube(tmp_path, "FREQ", "Hz", 1e9, -1e6, (key, 1e9))
    actual, velocity, *_ = read_cube(path, 4)
    np.testing.assert_array_equal(actual, cube)
    np.testing.assert_allclose(velocity, C_KMS * np.arange(3) / 1000)


@pytest.mark.parametrize("rest", [None, ("RESTFRQ", 0), ("RESTFREQ", -1), ("RESTFRQ", "nan"), ("RESTFRQ", "bad")])
def test_frequency_requires_valid_rest_frequency(tmp_path, rest):
    path, _ = write_cube(tmp_path, "FREQ", "Hz", 1e9, -1e6, rest)
    with pytest.raises(ValueError, match="RESTFRQ or RESTFREQ"):
        read_cube(path, 4)
