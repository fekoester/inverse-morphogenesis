"""Calibration diagnostics for amortised posteriors.

SBC (Talts et al. 2018): for theta* ~ p(theta), x ~ p(x|theta*), and L posterior
draws theta_l ~ q(theta|x), the rank r = #{l : theta_l,i < theta*_i} is uniform on
{0..L} for every i iff q is calibrated (marginally). We report per-dimension
chi^2 of the rank histogram and KS distance to uniform.

TARP (Lemos et al. 2023): pick a random reference point theta_r; the expected
coverage probability ECP(alpha) = P[ f(theta*) < alpha ], where
f = fraction of posterior draws closer to theta_r than theta* is. A calibrated
posterior gives ECP(alpha) = alpha for all alpha (necessary and sufficient for
the joint posterior when theta_r is drawn suitably).
"""
from __future__ import annotations

import numpy as np
import torch


def sbc_ranks(samples: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """samples: (L, n, D), truth: (n, D) -> ranks (n, D) in 0..L."""
    return (samples < truth[None]).sum(0)


def sbc_stats(ranks: torch.Tensor, L: int, n_bins: int = 20):
    r = ranks.cpu().numpy()
    n, D = r.shape
    out = []
    for i in range(D):
        hist, _ = np.histogram(r[:, i], bins=n_bins, range=(0, L + 1))
        exp = n / n_bins
        chi2 = float(((hist - exp) ** 2 / exp).sum())
        u = np.sort((r[:, i] + np.random.rand(n)) / (L + 1))
        ks = float(np.max(np.abs(u - (np.arange(1, n + 1) / n))))
        out.append({"chi2": chi2, "dof": n_bins - 1, "ks": ks, "hist": hist.tolist()})
    return out


def tarp(samples: torch.Tensor, truth: torch.Tensor, n_alpha: int = 50, seed: int = 0):
    """samples: (L, n, D) in a standardised space (e.g. the unit box). Returns (alpha, ecp)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    L, n, D = samples.shape
    ref = (torch.rand(n, D, generator=g) * 2 - 1).to(samples.device)  # uniform over the box
    d_samp = ((samples - ref[None]) ** 2).sum(-1)       # (L, n)
    d_true = ((truth - ref) ** 2).sum(-1)               # (n,)
    f = (d_samp < d_true[None]).float().mean(0)         # (n,)
    alpha = torch.linspace(0, 1, n_alpha)
    ecp = (f[None, :].cpu() < alpha[:, None]).float().mean(-1)
    return alpha.numpy(), ecp.numpy()


def coverage_hpd_marginal(samples: torch.Tensor, truth: torch.Tensor, levels=(0.5, 0.68, 0.9, 0.95)):
    """Central-interval marginal coverage per dimension. Returns {level: (D,) coverage}."""
    out = {}
    for lv in levels:
        lo = torch.quantile(samples, (1 - lv) / 2, dim=0)
        hi = torch.quantile(samples, 1 - (1 - lv) / 2, dim=0)
        out[lv] = ((truth >= lo) & (truth <= hi)).float().mean(0).cpu().numpy()
    return out
