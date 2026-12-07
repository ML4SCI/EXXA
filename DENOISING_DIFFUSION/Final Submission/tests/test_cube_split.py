"""Regression tests for grouped splits of line-emission cubes."""

import pytest

from src.data.cube_split import split_cubes


@pytest.fixture
def cubes(tmp_path):
    for run_id, variant in [(1, 0), (1, 1), (2, 0), (3, 0)]:
        folder = tmp_path / f"run_{run_id:04d}_00100_rt_{variant:02d}"
        folder.mkdir()
        (folder / "clean.fits").touch()
        (folder / "dirty.fits").touch()
    return tmp_path


def test_high_validation_fraction_keeps_train_group(cubes):
    options = dict(n_holdout=1, val_fraction=0.9, seed=42, verbose=False)
    splits = split_cubes(cubes, **options)

    assert splits == split_cubes(cubes, **options)
    assert sum(map(len, splits)) == 4
    assert all(len({cube["run_id"] for cube in split}) == 1 for split in splits)
    assert len({split[0]["run_id"] for split in splits}) == 3


@pytest.mark.parametrize(
    "options, parameter",
    [
        ({"n_holdout": -1, "val_fraction": 0.2}, "n_holdout"),
        ({"n_holdout": 1, "val_fraction": -0.1}, "val_fraction"),
        ({"n_holdout": 1, "val_fraction": 1.0}, "val_fraction"),
        ({"n_holdout": 1, "val_fraction": float("nan")}, "val_fraction"),
    ],
)
def test_invalid_split_options_raise_clear_errors(cubes, options, parameter):
    with pytest.raises(ValueError, match=parameter):
        split_cubes(cubes, verbose=False, **options)
