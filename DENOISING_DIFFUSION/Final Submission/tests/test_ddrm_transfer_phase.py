"""The transfer function must keep the beam's sign and phase (#45).

``beam_transfer_function`` used to return ``|FFT(beam)|``, so ``apply_operator`` convolved
with the magnitude of the beam instead of the beam, and ``ddrm_steps`` divided the measured
modes by that magnitude. The Gaussian beam in the existing test hides it, because its
transfer is real and positive; a beam whose transfer goes negative does not.
"""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.forward_operator import apply_beam
from src.training.ddrm import apply_operator, beam_singular_values, beam_transfer_function

N = 128


def _beams():
    yy, xx = np.mgrid[-20:21, -20:21].astype(float)
    r = np.hypot(xx, yy)
    return {
        "gaussian": np.exp(-(r**2) / 18),
        "sign-changing": np.exp(-(r**2) / 32) * np.cos(r / 2),
    }


def _relative_error(beam: np.ndarray, img: np.ndarray) -> float:
    reference = apply_beam(img, beam)[0]
    got = apply_operator(
        torch.from_numpy(img).float()[:, None], beam_transfer_function(beam, (N, N))
    )[0, 0].numpy()
    return float(np.abs(got - reference).max() / np.abs(reference).max())


def test_the_reported_case_reproduces_and_then_matches():
    img = np.random.default_rng(0).random((1, N, N)) - 0.5

    for name, beam in _beams().items():
        error = _relative_error(beam, img)
        assert error < 1e-5, f"{name} beam: apply_operator differs by {error:.3e}"


def test_the_gaussian_control_still_matches():
    # The case that already worked must keep working: the fix must not trade one for
    # the other.
    img = np.random.default_rng(1).random((1, N, N)) - 0.5
    assert _relative_error(_beams()["gaussian"], img) < 1e-5


def test_the_transfer_function_carries_a_negative_mode():
    beam = _beams()["sign-changing"]

    transfer = beam_transfer_function(beam, (N, N))
    singular = beam_singular_values(beam, (N, N))

    assert torch.is_complex(transfer)
    assert bool((transfer.real < 0).any()), "no negative mode: the beam would not test this"
    assert torch.allclose(singular, transfer.abs())
    assert bool((singular >= 0).all())


def test_dividing_by_the_transfer_inverts_the_convolution_for_a_sign_changing_beam():
    img = np.random.default_rng(2).random((1, N, N)) - 0.5
    beam = _beams()["sign-changing"]
    transfer = beam_transfer_function(beam, (N, N))

    dirty = apply_operator(torch.from_numpy(img).float()[:, None], transfer)

    # Only the modes the beam actually passes can be inverted; where the transfer is
    # near zero the division amplifies nothing but rounding, which is the same reason
    # DDRM hands those modes to the prior.
    usable = transfer.abs() > 1e-3 * transfer.abs().max()
    original = torch.fft.fft2(torch.from_numpy(img).float()[:, None])
    recovered = torch.fft.fft2(dirty) / torch.where(
        usable[None, None], transfer[None, None], torch.ones_like(transfer)[None, None]
    )

    error = float(
        (recovered - original).abs()[usable[None, None]].max()
        / original.abs()[usable[None, None]].max()
    )
    assert error < 1e-4, f"the operator is not invertible by its transfer: {error:.3e}"
