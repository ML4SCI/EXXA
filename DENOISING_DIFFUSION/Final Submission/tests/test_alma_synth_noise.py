"""Regression tests with synthetic line-free noise planes."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from alma_unified import synth_noise


@pytest.mark.parametrize("planes", [np.zeros((3, 4, 4)), np.ones((3, 4, 4))])
def test_constant_adjacent_planes(planes):
    out, rho = synth_noise(planes, [0, 1, 2], 5, seed=11)
    assert rho == 0.0
    assert out.dtype == np.float32
    assert out.shape == (5, 4, 4)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, 0)


def test_mixed_correlations():
    plane = np.arange(16).reshape(4, 4)
    cube = np.stack([plane, plane, np.zeros_like(plane), -plane])
    out, rho = synth_noise(cube, [0, 1, 2, 3], 5, seed=11)
    assert rho == 0.95
    assert np.isfinite(out).all()


def test_seeded_valid_noise():
    rng = np.random.default_rng(2)
    cube = rng.normal(size=(4, 4, 4))
    cube[1:] += cube[:1]
    expected_rho = float(np.clip(np.mean([
        np.corrcoef(a.ravel(), b.ravel())[0, 1]
        for a, b in zip(cube[:-1], cube[1:])
    ]), 0, 0.95))
    centered = cube - cube.mean((1, 2), keepdims=True)
    amp = np.sqrt(np.mean(np.abs(np.fft.rfft2(centered)) ** 2, axis=0)) / 4
    rng = np.random.default_rng(11)
    expected = []
    for _ in range(5):
        e = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((4, 4))) * amp, s=(4, 4))
        expected.append(e if not expected else
                        expected_rho * expected[-1] + (1 - expected_rho ** 2) ** 0.5 * e)
    out, rho = synth_noise(cube, [0, 1, 2, 3], 5, seed=11)
    assert rho == expected_rho
    np.testing.assert_array_equal(out, np.asarray(expected, dtype=np.float32))
