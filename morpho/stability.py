"""Linear stability of the homogeneous steady state (HSS), batched.

For u = (A, B), the linearisation about the HSS u* is
    du_t = J0 du + diag(1, d) du_xx  ->  lambda(k) = eig(J(k)),  J(k) = J0 - k^2 diag(1, d).

Turing (diffusion-driven) instability of a 2-species system:
    tr J0 < 0,  det J0 > 0,  and  min_{k^2} det J(k) < 0, where
    det J(k) = d k^4 - (d f_A + g_B) k^2 + det J0
    k_c^2 = (d f_A + g_B) / (2 d),  det_min = det J0 - (d f_A + g_B)^2 / (4 d).
Hopf of the HSS at k = 0: tr J0 = 0 with det J0 > 0.

3-component "mk" (hormone C sets the inhibitor lifetime, see models.py): at the
HSS C* = A*. C is homogeneous, so it enters only the k = 0 mode; for k != 0 the
2x2 relation above holds with C = C*. At k = 0 the 3x3 Jacobian
    [[f_A, f_B, 0], [g_A, g_B, rho B*/C*^2], [rho_c, 0, -rho_c]]
decides, and "hopf" means: its leading eigenvalue has Re > 0 and Im != 0.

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
    th = {k: v.double() for k, v in theta_dict(log10_theta[:, :5].double()).items()}
    if model_name == "ai":
        def Bof(A):
            return A * A + th["k_b"] / th["rho"]

        def F(A):
            A2 = A * A
            return (A2 / Bof(A) + th["k_a"]) / (1 + th["k_s"] * A2) - A
        lo = torch.zeros_like(th["d"])
        hi = 1 + th["k_a"] + 1e-6
    elif model_name == "mk":
        th = {k: v.double() for k, v in theta_dict(log10_theta.double(), MODELS["mk"].prior.names).items()}

        def Bof(A):   # C* = A*:  B* = P(A*) A* / rho
            return A * A / (1 + th["k_s"] * A * A) * A / th["rho"]

        def F(A):
            A2 = A * A
            return A2 / (1 + th["k_s"] * A2) / (th["k_b"] + Bof(A)) + th["k_a"] - A
        # log-spaced scan: the rest state sits near k_a, far below the active level
        hi = th["k_a"] + 1 / (th["k_s"] * th["k_b"]) + 1
        s = torch.logspace(-8, 0, n_scan, dtype=torch.float64, device=hi.device)[None, :]
        grid = torch.cat([torch.zeros_like(hi), hi * s], 1)
        Fg = F(grid)
        change = (torch.sign(Fg[:, 1:]) * torch.sign(Fg[:, :-1])) < 0
        n_roots = change.sum(-1)
        first = torch.argmax(change.int(), dim=-1, keepdim=True)
        A = _bisect(F, torch.gather(grid, 1, first), torch.gather(grid, 1, first + 1))
        return A.float(), Bof(A).float(), n_roots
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
    th = {k: v.double() for k, v in theta_dict(log10_theta.double(), model.prior.names).items()}
    if getattr(model, "hormone", False):
        th["C"] = A.double().detach()   # C* = A*, held fixed (the C column is added at k = 0)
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


def k0_jacobian_hormone(J, A, B, th):
    """3x3 k = 0 Jacobian of the mk model at the HSS (C* = A*). J: (b,4), the A-B block."""
    fA, fB, gA, gB = [x.double() for x in J.unbind(-1)]
    A, B = A.double(), B.double()
    rho, rc = th["rho"][:, 0], th["rho_c"][:, 0]
    z = torch.zeros_like(fA)
    gC = rho * B / torch.clamp(A, min=1e-12) ** 2
    rows = [torch.stack([fA, fB, z], -1), torch.stack([gA, gB, gC], -1), torch.stack([rc, z, -rc], -1)]
    return torch.stack(rows, -2)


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
    if getattr(MODELS[model_name], "hormone", False):
        th = theta_dict(log10_theta.double(), MODELS[model_name].prior.names)
        J3 = k0_jacobian_hormone(J, A[:, 0], B[:, 0], th)
        ev = torch.linalg.eigvals(J3)
        lead = torch.argmax(ev.real, -1, keepdim=True)
        re0 = torch.gather(ev.real, 1, lead)[:, 0].float()
        im0 = torch.gather(ev.imag, 1, lead)[:, 0].abs().float()
        re[:, 0], im[:, 0] = re0, im0
        hopf = (re0 > 0) & (im0 > 1e-9)
        tr0 = J3.diagonal(dim1=-2, dim2=-1).sum(-1).float()
        det0 = torch.linalg.det(J3).float()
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
