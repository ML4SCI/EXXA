"""read_cube (experiments/alma_unified.py) on the ways a valid FITS image cube can be stored: images that are not square, integer and scaled pixels, the Stokes axis
before or after the spectral one. What it cannot read (two Stokes planes, a compressed file, an image in an extension, a wavelength axis) must raise a clear error,
never return a wrong cube. Run: PYTHONPATH=. python3 tests/test_alma_input_layouts.py"""
import gzip, os, sys, tempfile
import numpy as np
from astropy.io import fits
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import alma_unified as au

C = 6
VEL = np.arange(C) * 0.1 - 0.6
SPEC = {"CTYPE": "VRAD", "CUNIT": "m/s", "CRPIX": 1.0, "CRVAL": -600.0, "CDELT": 100.0}
STOKES = {"CTYPE": "STOKES", "CUNIT": "", "CRPIX": 1.0, "CRVAL": 1.0, "CDELT": 1.0}


def header(*axes, **more):
    h = fits.Header()
    h.update({"CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CDELT1": -1e-5, "CDELT2": 1e-5, "CRPIX1": 8.5, "CRPIX2": 8.5, "BMAJ": 5e-5, "BMIN": 5e-5, "RESTFRQ": 3.45e11})
    for k, ax in enumerate(axes, 3):
        h.update({f"{key}{k}": v for key, v in ax.items()})
    h.update(more)
    return h


def refused(path, *words):
    try:
        au.read_cube(path, 0)
    except ValueError as e:
        assert all(w in str(e) for w in words), str(e)
        return True
    return False


with tempfile.TemporaryDirectory() as d:
    p = f"{d}/x.fits"

    # not square: the crop is square, centred on both axes, and EXXAOX / EXXAOY (the output WCS) say where it was taken
    for ny, nx in ((80, 48), (48, 80), (81, 50), (64, 64)):
        img = np.arange(ny * nx, dtype=np.float32).reshape(ny, nx)
        fits.writeto(p, np.repeat(img[None], C, 0), header(SPEC), overwrite=True)
        for crop in (0, 1024, 32):
            cube, _, hdr, *_ = au.read_cube(p, crop)
            c = min(ny, nx, crop or 10 ** 6); c -= c % 2
            oy, ox = (ny - c) // 2, (nx - c) // 2
            assert cube.shape == (C, c, c), (ny, nx, crop, cube.shape)
            assert np.array_equal(cube[0], img[oy:oy + c, ox:ox + c]), (ny, nx, crop)
            assert (hdr["EXXAOY"], hdr["EXXAOX"]) == (oy, ox), (ny, nx, crop)
    print("not square ok")

    # stored numbers -> physical values, as astropy reads them (BLANK -> 0, like NaN outside the primary beam)
    rng = np.random.default_rng(0)
    for dtype, more in (("i2", {}), ("i2", {"BSCALE": 1e-5, "BZERO": 0.02, "BLANK": -32768}), ("i4", {"BSCALE": 1e-10, "BZERO": -0.1, "BLANK": -2147483648}),
                        ("u1", {"BSCALE": 0.5}), ("i8", {"BSCALE": 1e-3}), ("f4", {"BSCALE": 1e-3, "BZERO": 1.0}), ("f8", {}), ("f4", {})):
        raw = rng.integers(0, 200, (C, 16, 16)).astype(dtype)
        if "BLANK" in more:
            raw[:, :2] = more["BLANK"]
        fits.writeto(p, raw, header(SPEC), overwrite=True)
        for k, v in more.items():                                            # set in the file: writeto would apply or drop them
            fits.setval(p, k, value=v)
        want = np.nan_to_num(np.asarray(fits.getdata(p), dtype=np.float64), nan=0.0)
        cube = au.read_cube(p, 0)[0]
        assert cube.dtype == np.float32 and np.allclose(cube, want, rtol=1e-6, atol=1e-9), (dtype, more, cube[0, 5, :3], want[0, 5, :3])
    print("integer and scaled pixels ok")

    # one Stokes plane, before or after the spectral axis: same cube, same velocities, and the header's axis 3 is the spectral one
    data = rng.normal(size=(C, 16, 16)).astype(np.float32)
    for arr, axes in ((data, (SPEC,)), (data[None], (SPEC, STOKES)), (data[:, None], (STOKES, SPEC))):
        fits.writeto(p, arr, header(*axes), overwrite=True)
        cube, velax, hdr, *_ = au.read_cube(p, 0)
        assert np.array_equal(cube, data) and np.allclose(velax, VEL), (arr.shape, velax)
        assert hdr["CTYPE3"] == "VRAD" and hdr["CRVAL3"] == -600.0, arr.shape
    print("Stokes axis order ok")

    # refused, saying why
    fits.writeto(p, np.stack([data, data]), header(SPEC, STOKES), overwrite=True)
    assert refused(p, "STOKES")
    fits.writeto(p, data[:2, None], header(STOKES, STOKES), overwrite=True)      # the only long axis is not a spectral one
    assert refused(p, "STOKES")
    fits.writeto(p, data, header(dict(SPEC, CTYPE="WAVE", CUNIT="m")), overwrite=True)
    assert refused(p, "WAVE")
    fits.writeto(p, data[:1], header(SPEC), overwrite=True)                      # a single channel has no spectral axis to work along
    assert refused(p, "spectral axis")
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, header(SPEC))]).writeto(p, overwrite=True)
    assert refused(p, "first HDU")
    fits.writeto(p, data, header(SPEC), overwrite=True)
    with open(p, "rb") as f, gzip.open(p + ".gz", "wb") as g:
        g.write(f.read())
    assert refused(p + ".gz", "compressed")
    print("unreadable layouts refused ok")

    # a truncated download still gives its whole planes (and only those velocities)
    size = os.path.getsize(p)
    with open(p, "rb") as f:
        off = fits.open(p)[0]._data_offset; part = f.read(off + 4 * 16 * 16 * 4 + 100)
    open(p, "wb").write(part)
    cube, velax, *_ = au.read_cube(p, 0)
    assert np.array_equal(cube, data[:4]) and np.allclose(velax, VEL[:4]), (cube.shape, size)
    print("truncated file ok")
