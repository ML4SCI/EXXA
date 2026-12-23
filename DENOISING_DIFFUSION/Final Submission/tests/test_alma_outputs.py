"""What experiments/alma_unified.py writes: the denoised cube carries a spectral axis that gives every plane its own velocity (also when read_cube reversed the
planes), the 2-D maps carry the right units and no third axis, and a crash in an optional check after the denoising does not lose the denoised cube. main() runs on
a tiny synthetic cube with the network replaced by a pass-through, so no checkpoint is needed. Run: PYTHONPATH=. python3 tests/test_alma_outputs.py"""
import contextlib, io, json, os, sys, tempfile
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import alma_unified as au

C, n, NU0 = 60, 64, 3.305e11
VEL = (np.arange(C) - 25) * 0.1                                             # km/s; not symmetric about 0, so a reversed axis cannot pass by accident
yy, xx = np.indices((n, n), dtype=np.float32)
disc = np.exp(-0.5 * (np.hypot(yy - 32, xx - 32) / 7.0) ** 2)
CUBE = np.random.default_rng(0).standard_normal((C, n, n)).astype(np.float32) * 0.05
CUBE += (np.exp(-0.5 * ((VEL - 0.4) / 0.4) ** 2)[:, None, None] * disc[None]).astype(np.float32)   # plane i of CUBE is at VEL[i]


def make(path, kind):
    """The same sky (plane at velocity VEL[i] = CUBE[i]) stored four ways."""
    h = fits.Header()
    h.update({"CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CUNIT1": "deg", "CUNIT2": "deg", "CDELT1": -5e-6, "CDELT2": 5e-6, "CRVAL1": 50.0, "CRVAL2": 20.0,
              "CRPIX1": 32.5, "CRPIX2": 32.5, "RADESYS": "FK5", "EQUINOX": 2000.0, "BMAJ": 3e-5, "BMIN": 3e-5, "BPA": 0.0, "BUNIT": "Jy/beam", "SPECSYS": "LSRK"})
    flip = kind in ("freq up", "vel down")
    vel = VEL[::-1] if flip else VEL
    if kind.startswith("freq"):
        nu = NU0 * (1 - vel / au.C_KMS)
        h.update({"CTYPE3": "FREQ", "CUNIT3": "Hz", "CRPIX3": 7.0, "CRVAL3": nu[6], "CDELT3": nu[1] - nu[0], "RESTFRQ": NU0})
    else:
        h.update({"CTYPE3": "VRAD", "CUNIT3": "m/s", "CRPIX3": 7.0, "CRVAL3": vel[6] * 1000, "CDELT3": (vel[1] - vel[0]) * 1000, "RESTFREQ": NU0})
    fits.writeto(path, CUBE[::-1] if flip else CUBE, h, overwrite=True)


def run(cube, out, *extra):
    """main() with the network replaced by a pass-through; returns the exception it ended with, or None."""
    argv, sys.argv = sys.argv, ["alma_unified.py", "--cube", cube, "--ckpt", "none.pth", "--out", out, "--crop", "48", *extra]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            au.main()
    except (Exception, SystemExit) as e:
        return e
    finally:
        sys.argv = argv


au.load_models = lambda paths: (None, "wiener")
au.run_scaled = lambda a, model, arm, d, w, dv, beam_px: d.copy()

with tempfile.TemporaryDirectory() as tmp:
    for kind in ("vel up", "vel down", "freq up", "freq down"):
        src, out = f"{tmp}/{kind.replace(' ', '_')}.image.fits", f"{tmp}/{kind}"
        make(src, kind)
        err = run(src, out)
        assert err is None, (kind, repr(err))
        base = f"{out}/{kind.replace(' ', '_')}"
        den, h = fits.getdata(f"{base}_denoised.fits"), fits.getheader(f"{base}_denoised.fits")

        # every plane sits at the velocity its header gives it: read back with plain astropy, not with read_cube
        assert h.get("CTYPE3") == ("FREQ" if kind.startswith("freq") else "VRAD"), (kind, h.get("CTYPE3"))
        world = WCS(h).spectral.pixel_to_world_values(np.arange(C))
        vel = au.C_KMS * (1 - world / NU0) if kind.startswith("freq") else world / 1000
        assert np.allclose(vel, VEL, atol=1e-6), (kind, vel[:3], VEL[:3])
        assert np.allclose(den, CUBE[:, 8:56, 8:56], atol=1e-6), kind       # planes ascending in velocity: alma_refit, alma_s7, kink_check and alma_flux_check rely on it

        # read_cube reads its own output back to the same cube and velocities
        back, v_back, *_ = au.read_cube(f"{base}_denoised.fits", 48)
        assert np.allclose(v_back, VEL, atol=1e-6) and np.array_equal(back, den), kind
        assert h["RADESYS"] == "FK5" and h["EQUINOX"] == 2000.0 and h["SPECSYS"] == "LSRK" and h["BUNIT"] == "Jy/beam", kind
        sky = [WCS(fits.getheader(p)).celestial.pixel_to_world_values(x, x) for p, x in ((src, 32), (f"{base}_denoised.fits", 24))]
        assert np.allclose(*sky, atol=1e-9), (kind, sky)                     # same sky position at the same source pixel (cropped by 8)

        # the maps are 2-D images in their own units
        for tag, unit in (("m0_raw", "Jy/beam.km/s"), ("m0_den", "Jy/beam.km/s"), ("m1_raw", "km/s"), ("m1_den", "km/s"), ("m2_raw", "km/s"), ("m2_den", "km/s")):
            m = fits.getheader(f"{base}_{tag}.fits")
            assert m["NAXIS"] == 2 and m["BUNIT"] == unit and "CTYPE3" not in m and WCS(m).naxis == 2, (kind, tag, m.get("BUNIT"))
    print("spectral axis and units ok")

    src, out = f"{tmp}/vel_up.image.fits", f"{tmp}/vel up"
    assert run(src, out, "--boot", "2") is None
    assert fits.getheader(f"{out}/vel_up_m1_boot_std.fits")["BUNIT"] == "m/s"

    # an optional check that crashes after the denoising: the cube and the maps are kept. report.json is not written (the Kaggle kernels take it as "this disc is
    # done"), and the one left by the earlier run in the same folder is gone, so it cannot be read as the report of the new cube.
    assert os.path.exists(f"{out}/report.json")

    def broken(*args):
        raise RuntimeError("check failed")
    original, au.bootstrap_m1 = au.bootstrap_m1, broken
    os.remove(f"{out}/vel_up_denoised.fits")
    err = run(src, out, "--boot", "2")
    au.bootstrap_m1 = original
    assert isinstance(err, RuntimeError), repr(err)
    assert os.path.exists(f"{out}/vel_up_denoised.fits") and os.path.exists(f"{out}/vel_up_m1_den.fits"), sorted(os.listdir(out))
    assert not os.path.exists(f"{out}/report.json")
    print("late crash keeps the denoised cube ok")

    # a wrong --inject-dir is refused before the (long) denoising, naming the missing file
    called = []
    passthrough, au.run_scaled = au.run_scaled, lambda *args: called.append(1)
    err = run(src, f"{tmp}/inj", "--inject-dir", f"{tmp}/nothere")
    au.run_scaled = passthrough
    assert isinstance(err, SystemExit) and err.code == 2 and not called, (repr(err), called)
    print("missing injection cube refused up front ok")
