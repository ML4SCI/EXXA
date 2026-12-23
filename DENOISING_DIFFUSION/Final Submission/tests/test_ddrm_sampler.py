"""
DDRM's sampler (`ddrm_steps`), validated end to end without a trained model.

`tests/test_ddrm.py` checks the operator machinery; this checks the reverse process itself.
A trained prior is replaced by the one denoiser whose exact answer is known: for a white
Gaussian prior x0 ~ N(0, v I), the Bayes-optimal noise prediction is

    E[eps | x_t] = sqrt(1 - a_t) * x_t / (a_t * v + 1 - a_t).

With that denoiser, `ddrm_steps` must:

  1. hand the network variance-PRESERVING inputs (std ~1 at the first step, ~sqrt(v) at the
     last), because that is the only distribution the network was trained on;
  2. reproduce the statistics of the reference algorithm -- a literal dense-SVD port of
     Kawar et al.'s `efficient_generalized_steps` -- in every band of measurement SNR;
  3. reduce to plain DDIM where the beam measured nothing.

A sampler that is wrong here still returns plausible-looking images, so none of this shows
up as a crash -- it shows up as a prior that is over-smoothed where it should invent detail
and noisy where it should trust the data.

    PYTHONPATH=. python3 tests/test_ddrm_sampler.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.training.ddrm import apply_operator, beam_transfer_function, ddrm_steps
from src.training.diffusion import compute_alpha

failures = []


def check(name, cond, detail=""):
    print(f"  {'OK  ' if cond else 'FAIL'}  {name}{('  -- ' + detail) if detail else ''}")
    if not cond:
        failures.append(name)


T, V_PRIOR = 1000, 0.04
ETA, ETA_B = 0.85, 1.0
BETAS = torch.linspace(1e-4, 2e-2, T, dtype=torch.float64)
ABAR = (1 - BETAS).cumprod(0)
SEQ = list(range(0, T, T // 50))


class GaussianOracle(torch.nn.Module):
    """Exact E[eps | x_t] for a white N(0, V_PRIOR) prior; optionally records its inputs."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x, t):
        self.seen.append((int(t[0]), float(x.std())))
        a = ABAR.to(x.dtype)[t.long()].view(-1, 1, 1, 1)
        return (1 - a).sqrt() * x / (a * V_PRIOR + 1 - a)


def gaussian_beam(n_pix, fwhm_sigma):
    yy, xx = np.mgrid[-n_pix:n_pix + 1, -n_pix:n_pix + 1].astype(float)
    beam = np.exp(-(xx ** 2 + yy ** 2) / (2 * fwhm_sigma ** 2))
    return beam / beam.sum()


def kawar_reference(y, transfer, sigma_y, model):
    """Literal port of bahjat-kawar/ddrm `efficient_generalized_steps` with a dense SVD."""
    n, _, H, W = y.shape
    D = H * W
    eye = torch.eye(D, dtype=y.dtype).view(D, 1, H, W)
    A = apply_operator(eye, transfer).view(D, D).T            # y_vec = A @ x_vec
    U, singulars, Vh = torch.linalg.svd(A)
    V = Vh.T

    U_t_y = y.view(n, -1) @ U
    sig_inv_U_t_y = U_t_y / singulars
    a_T = compute_alpha(BETAS, (torch.ones(n) * SEQ[-1]).long())
    sig_T = (1 - a_T).sqrt() / a_T.sqrt()
    large = torch.where(singulars * sig_T[0, 0, 0, 0] > sigma_y)
    inv = torch.zeros(D, dtype=y.dtype)
    inv[large] = sigma_y / singulars[large]
    init = torch.zeros(n, D, dtype=y.dtype)
    init[:, large[0]] = U_t_y[:, large[0]] / singulars[large].view(1, -1)
    remaining = (sig_T.view(-1, 1) ** 2 - inv.view(1, -1) ** 2).clamp_min(0).sqrt()
    init = (init + remaining * torch.randn(n, D, dtype=y.dtype)) / sig_T.view(-1, 1)
    xs = [(init @ V.T).view(n, 1, H, W)]

    for i, j in zip(reversed(SEQ), reversed([-1] + SEQ[:-1])):
        t = torch.ones(n) * i
        at = compute_alpha(BETAS, t.long())
        an = compute_alpha(BETAS, (torch.ones(n) * j).long())
        xt = xs[-1]
        et = model(xt, t)
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
        sig_n = ((1 - an).sqrt() / an.sqrt())[0, 0, 0, 0]
        Vt_x0 = x0_t.view(n, -1) @ V
        before = singulars * sig_n > sigma_y
        after = singulars * sig_n < sigma_y
        std_n = sig_n * ETA
        tilde = torch.sqrt(sig_n ** 2 - std_n ** 2)
        diff_b = torch.sqrt((sig_n ** 2 - sigma_y ** 2 / singulars[before] ** 2 * ETA_B ** 2)
                            .clamp_min(0))
        nxt = Vt_x0 + tilde * (et.view(n, -1) @ V) + std_n * torch.randn_like(Vt_x0)
        nxt[:, after] = (Vt_x0[:, after]
                         + tilde * ((U_t_y - Vt_x0 * singulars) / sigma_y)[:, after]
                         + std_n * torch.randn_like(Vt_x0[:, after]))
        nxt[:, before] = (sig_inv_U_t_y[:, before] * ETA_B + (1 - ETA_B) * Vt_x0[:, before]
                          + diff_b * torch.randn_like(U_t_y)[:, before])
        xs.append(an.sqrt() * (nxt @ V.T).view(n, 1, H, W))
    return xs[-1]


def band_stats(out, y, transfer, sigma_y):
    """Per measurement-SNR band: (mean-sq error vs the exact posterior mean, output power), / v."""
    F = lambda z: torch.fft.fft2(z, norm="ortho")
    s = transfer[None, None]
    mu = s * V_PRIOR * F(y) / (s ** 2 * V_PRIOR + sigma_y ** 2)
    snr = (s * V_PRIOR ** 0.5 / sigma_y).expand_as(out)
    Fo = F(out)
    stats = {}
    for lo, hi in [(0.0, 0.3), (0.3, 3.0), (3.0, np.inf)]:
        m = (snr >= lo) & (snr < hi)
        if m.any():
            stats[(lo, hi)] = ((Fo - mu)[m].abs().pow(2).mean().item() / V_PRIOR,
                               Fo[m].abs().pow(2).mean().item() / V_PRIOR)
    return stats


print("=" * 70)
print("DDRM sampler vs the exact-denoiser reference")
print("=" * 70)

# --- 1. the network must only ever see variance-preserving inputs ----------------------
print("\ncase 1  network inputs stay on the training distribution")
torch.manual_seed(0)
N = 64
transfer64 = beam_transfer_function(gaussian_beam(10, 2.0), (N, N))
x0 = torch.randn(16, 1, N, N) * V_PRIOR ** 0.5
sigma_y = 1e-3
y = apply_operator(x0, transfer64)
oracle = GaussianOracle()
ddrm_steps(y, SEQ, oracle, BETAS.float(), transfer64, sigma_y=sigma_y, eta=ETA, eta_b=ETA_B)
first_std, last_std = oracle.seen[0][1], oracle.seen[-1][1]
check("first-step input has unit scale (x_T is ~pure noise in VP form)",
      0.8 < first_std < 1.2, f"std {first_std:.3f}, expected ~1")
check("last-step input has the prior's scale",
      0.5 * V_PRIOR ** 0.5 < last_std < 1.5 * V_PRIOR ** 0.5,
      f"std {last_std:.3f}, expected ~{V_PRIOR ** 0.5:.2f}")
check("no step feeds the network a blown-up input",
      max(s for _, s in oracle.seen) < 1.5,
      f"max input std {max(s for _, s in oracle.seen):.3f}")

# --- 2. statistics must match Kawar et al.'s reference implementation -------------------
print("\ncase 2  matches a literal port of Kawar et al. (dense SVD) in every SNR band")
torch.set_default_dtype(torch.float64)
try:
    N, B = 12, 1500
    transfer12 = beam_transfer_function(gaussian_beam(3, 1.2), (N, N)).double()
    for sigma_y in (0.02, 0.002):
        torch.manual_seed(1)
        x0 = torch.randn(B, 1, N, N) * V_PRIOR ** 0.5
        y = apply_operator(x0, transfer12) + sigma_y * torch.randn(B, 1, N, N)
        ref = band_stats(kawar_reference(y, transfer12, sigma_y, GaussianOracle()),
                         y, transfer12, sigma_y)
        got_x = ddrm_steps(y, SEQ, GaussianOracle(), BETAS, transfer12, sigma_y=sigma_y,
                           eta=ETA, eta_b=ETA_B)[0][-1]
        got = band_stats(got_x, y, transfer12, sigma_y)
        for band in ref:
            (re, rp), (ge, gp) = ref[band], got[band]
            check(f"sigma_y={sigma_y} SNR band {band}: error and power match the reference",
                  abs(ge - re) < 0.03 + 0.1 * re and abs(gp - rp) < 0.03 + 0.1 * rp,
                  f"error {ge:.3f} vs {re:.3f}, power {gp:.3f} vs {rp:.3f}")
finally:
    torch.set_default_dtype(torch.float32)

# --- 3. with nothing measured, DDRM is DDIM on the prior --------------------------------
print("\ncase 3  a beam that measures nothing leaves the prior in charge")
torch.manual_seed(2)
N = 16
y = torch.zeros(64, 1, N, N)
out = ddrm_steps(y, list(range(0, T, T // 250)), GaussianOracle(), BETAS.float(),
                 torch.zeros(N, N), sigma_y=0.01, eta=0.0)[0][-1]
ratio = float(out.var() / V_PRIOR)
check("eta=0 with a null operator samples the prior's variance", 0.85 < ratio < 1.1,
      f"output var / prior var = {ratio:.3f}")
check("and ignores the (empty) measurement", abs(float(out.mean())) < 0.01,
      f"mean {float(out.mean()):.4f}")

print("\n" + "-" * 70)
if failures:
    print(f"{len(failures)} FAILED: {', '.join(failures)}")
    sys.exit(1)
print("all checks passed")
sys.exit(0)
