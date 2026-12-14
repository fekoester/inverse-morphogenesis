"""Linear stability of the homogeneous steady state (HSS), batched.

For u = (A, B), the linearisation about the HSS u* is
    du_t = J0 du + diag(1, d) du_xx  ->  lambda(k) = eig(J(k)),  J(k) = J0 - k^2 diag(1, d).

Turing (diffusion-driven) instability of a 2-species system:
    tr J0 < 0,  det J0 > 0,  and  min_{k^2} det J(k) < 0, where
    det J(k) = d k^4 - (d f_A + g_B) k^2 + det J0
    k_c^2 = (d f_A + g_B) / (2 d),  det_min = det J0 - (d f_A + g_B)^2 / (4 d).
Hopf of the HSS at k = 0: tr J0 = 0 with det J0 > 0.

Note: excitable, oscillatory-chaotic and travelling-wave shell patterns are not
all captured by linear stability of the HSS. These quantities are one input to
the regime map; the empirical classifier (later milestone) is the other.
"""
from __future__ import annotations

import torch

from .models import MODELS, theta_dict


def _bisect(F, lo, hi, iters=80):
    flo = F(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = F(mid)
        left = torch.sign(fm) == torch.sign(flo)
        lo = torch.where(left, mid, lo)
        flo = torch.where(left, fm, flo)
        hi = torch.where(left, hi, mid)
    return 0.5 * (lo + hi)


def hss(model_name: str, log10_theta: torch.Tensor, n_scan: int = 512):
    """Homogeneous steady state with sigma = 1.

    Returns (A*, B*, n_roots). If several HSS exist, the smallest-A root is
    returned and n_roots > 1 flags it.
    """
    th = {k: v.double() for k, v in theta_dict(log10_theta.double()).items()}
    if model_name == "ai":
        def Bof(A):
            return A * A + th["k_b"] / th["rho"]

        def F(A):
            A2 = A * A
            return (A2 / Bof(A) + th["k_a"]) / (1 + th["k_s"] * A2) - A
        lo = torch.zeros_like(th["d"])
        hi = 1 + th["k_a"] + 1e-6
    elif model_name == "as":
        def Bof(A):
            return (th["k_b"] - A) / th["rho"]

        def F(A):
            A2 = A * A
            return Bof(A) * (A2 / (1 + th["k_s"] * A2) + th["k_a"]) - A
        lo = torch.zeros_like(th["d"])
        hi = th["k_b"].clone()
    else:
        raise ValueError(model_name)

    # Count sign changes on a scan grid, then bisect the first bracket.
    s = torch.linspace(0, 1, n_scan, dtype=torch.float64, device=lo.device)[None, :]
    grid = lo + (hi - lo) * s
    Fg = F(grid)
    sgn = torch.sign(Fg)
    change = (sgn[:, 1:] * sgn[:, :-1]) < 0
    n_roots = change.sum(-1)
    first = torch.argmax(change.int(), dim=-1, keepdim=True)
    a_lo = torch.gather(grid, 1, first)
    a_hi = torch.gather(grid, 1, first + 1)
    # if no sign change found on the grid (should not happen), fall back to full bracket
    none = (n_roots == 0)[:, None]
    a_lo = torch.where(none, lo, a_lo)
    a_hi = torch.where(none, hi, a_hi)
    A = _bisect(F, a_lo, a_hi)
    return A.float(), Bof(A).float(), n_roots


def jacobian(model_name: str, log10_theta: torch.Tensor, A, B):
    """Batched 2x2 Jacobian of the reaction terms at (A, B), sigma = 1."""
    model = MODELS[model_name]
    th = {k: v.double() for k, v in theta_dict(log10_theta.double()).items()}
    A = A.double().detach().requires_grad_(True)
    B = B.double().detach().requires_grad_(True)
    sigma = torch.ones_like(A)
    f, g = model.reaction(A, B, th, sigma)
    fA, fB = torch.autograd.grad(f.sum(), (A, B), retain_graph=True)
    gA, gB = torch.autograd.grad(g.sum(), (A, B))
    return torch.stack([fA, fB, gA, gB], -1).squeeze(1).float()  # (batch, 4)


def dispersion(J, d, k):
    """Re and Im of the leading eigenvalue of J(k). J: (b,4), d: (b,1), k: (K,)."""
    fA, fB, gA, gB = [J[:, i:i + 1] for i in range(4)]
    k2 = (k * k)[None, :]
    a = fA - k2
    dd = gB - d * k2
    tr = a + dd
    det = a * dd - fB * gA
    disc = tr * tr / 4 - det
    sq = torch.sqrt(torch.clamp(disc, min=0))
    re = tr / 2 + sq
    im = torch.sqrt(torch.clamp(-disc, min=0))
    return re, im


def stability_summary(model_name: str, log10_theta: torch.Tensor, k_max: float = 20.0,
                      n_k: int = 2000):
    """Linear-stability features for a batch of parameter vectors.

    Returns a dict of (batch,) tensors:
      A, B          : HSS
      n_roots       : number of HSS found on the scan grid
      trJ0, detJ0   : trace and determinant at k = 0
      turing        : bool, Turing conditions hold (analytic)
      hopf          : bool, HSS oscillatory-unstable at k = 0
      det_min, kc   : analytic minimum of det J(k) and its wavenumber
      max_re, k_star, im_at_star : numerical dispersion maximum
      regime        : 0 stable, 1 Turing, 2 Hopf(k=0), 3 other unstable
    """
    A, B, n_roots = hss(model_name, log10_theta)
    J = jacobian(model_name, log10_theta, A, B)
    d = torch.pow(10.0, log10_theta[:, :1])
    fA, fB, gA, gB = J.unbind(-1)
    dd = d[:, 0]
    tr0 = fA + gB
    det0 = fA * gB - fB * gA
    s = dd * fA + gB
    kc2 = s / (2 * dd)
    det_min = det0 - s * s / (4 * dd)
    turing = (tr0 < 0) & (det0 > 0) & (kc2 > 0) & (det_min < 0)
    hopf = (tr0 > 0) & (det0 > 0)
    k = torch.linspace(0, k_max, n_k, device=log10_theta.device)
    re, im = dispersion(J, d, k)
    max_re, idx = re.max(-1)
    k_star = k[idx]
    im_star = torch.gather(im, 1, idx[:, None])[:, 0]
    unstable = max_re > 0
    regime = torch.zeros_like(idx)
    regime = torch.where(unstable, torch.full_like(regime, 3), regime)
    regime = torch.where(turing, torch.full_like(regime, 1), regime)
    regime = torch.where(hopf & ~turing, torch.full_like(regime, 2), regime)
    return {
        "A": A[:, 0], "B": B[:, 0], "n_roots": n_roots,
        "trJ0": tr0, "detJ0": det0, "turing": turing, "hopf": hopf,
        "det_min": det_min, "kc": torch.sqrt(torch.clamp(kc2, min=0)),
        "max_re": max_re, "k_star": k_star, "im_at_star": im_star, "regime": regime,
    }
