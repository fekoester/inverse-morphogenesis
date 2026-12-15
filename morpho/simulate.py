"""Batched GPU simulator for 1D shell-pattern models.

The shell's growing edge is the x axis (N cells, no-flux ends); successive
image rows are successive times. Output is the activator field A(t, x) for
n_rows rows after a burn-in, i.e. a space-time diagram.

Time stepping is Lie splitting: an explicit Euler reaction step followed by the
exact diffusion propagator exp(dt D L_h). L_h is the second-difference
Laplacian with no-flux (Neumann) ends on a cell-centred grid, which the DCT-II
diagonalises with eigenvalues -(2 - 2 cos(pi j / N)) / h^2, j = 0..N-1. The
DCT is computed as an rFFT of the even extension [u, reverse(u)] (length 2N),
so diffusion imposes no step-size limit. The step limit is set by the
reaction only:
    dt_max_i = c_reac / max(1, rho_i).
All samples in a batch share the number of sub-steps per row,
n_sub = max_i ceil(dt_row_i / dt_max_i), so dt_i = dt_row_i / n_sub. Sort
samples by their required n_sub before batching (see required_substeps) to
avoid one stiff sample making the whole batch slow.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .models import MODELS, theta_dict
from .stability import hss

C_REAC = 0.1


@dataclass
class SimConfig:
    n_cells: int = 256
    n_rows: int = 128
    burn_rows: int = 64
    max_substeps: int = 200
    a_max: float = 1e4   # blow-up guard


def dt_max(log10_theta, nuis):
    th = theta_dict(log10_theta[:, :5])
    return C_REAC / torch.clamp(th["rho"], min=1.0)


def required_substeps(log10_theta, nuis):
    return torch.ceil(nuis["dt_row"] / dt_max(log10_theta, nuis))[:, 0].long()


def _lap_neumann(u, inv_h2):
    up = torch.cat([u[:, :1], u, u[:, -1:]], dim=1)
    return (up[:, 2:] - 2 * u + up[:, :-2]) * inv_h2


def neumann_eigs(n_cells, h, device=None):
    """Eigenvalues (positive) of -L_h for Neumann ends, indexed like rfft of length 2N."""
    j = torch.arange(n_cells + 1, device=device, dtype=torch.float32)
    return (2 - 2 * torch.cos(torch.pi * j / n_cells))[None, :] / h ** 2  # (b, N+1)


def diffuse(u, mult):
    """Apply a diagonal multiplier in DCT space. mult: (b, N+1)."""
    n = u.shape[1]
    ext = torch.cat([u, torch.flip(u, dims=[1])], dim=1)
    U = torch.fft.rfft(ext, dim=1)
    return torch.fft.irfft(U * mult, n=2 * n, dim=1)[:, :n]


@torch.no_grad()
def simulate(model_name: str, log10_theta: torch.Tensor, nuis: dict, cfg: SimConfig = SimConfig(),
             generator: torch.Generator | None = None):
    """Simulate a batch. Returns (A_rows, ok, info).

    A_rows : (batch, n_rows, n_cells) float32 activator field
    ok     : (batch,) bool, False if the run blew up, went NaN, or needed more
             than cfg.max_substeps sub-steps per row
    """
    model = MODELS[model_name]
    dev = log10_theta.device
    bsz = log10_theta.shape[0]
    N = cfg.n_cells
    th = theta_dict(log10_theta, model.prior.names)
    hormone = getattr(model, "hormone", False)

    n_req = required_substeps(log10_theta, nuis)
    n_sub = int(min(max(int(n_req.max().item()), 1), cfg.max_substeps))
    too_stiff = n_req > cfg.max_substeps
    dt = nuis["dt_row"] / n_sub  # (b,1)

    A0, B0, _ = hss(model_name, log10_theta)
    A0 = A0.to(dev)
    B0 = B0.to(dev)
    eta = torch.rand(bsz, N, generator=generator, device=dev) - 0.5
    sigma = 1 + nuis["delta"] * 2 * eta  # frozen source-density fluctuations
    pert = torch.rand(bsz, N, generator=generator, device=dev) - 0.5
    A = A0 * (1 + nuis["ic_amp"] * 2 * pert)
    B = B0.expand(bsz, N).clone()
    A = torch.clamp(A, min=0)
    if getattr(model, "seed_ic", False):
        # sparse activated cells (density ic_amp / 10), as in Meinhardt's program
        seeds = torch.rand(bsz, N, generator=generator, device=dev) < nuis["ic_amp"] / 10
        A = torch.where(seeds, torch.ones_like(A), A)
    if hormone:
        C = torch.full((bsz, 1), 0.5, device=dev)
        th["C"] = C
        c_trace = torch.empty(bsz, cfg.n_rows, device=dev)

    lam = neumann_eigs(N, nuis["h"], device=dev)
    mult_A = torch.exp(-dt * lam)
    mult_B = torch.exp(-dt * th["d"] * lam)
    out = torch.empty(bsz, cfg.n_rows, N, device=dev)
    ok = ~too_stiff

    total_rows = cfg.burn_rows + cfg.n_rows
    for r in range(total_rows):
        for _ in range(n_sub):
            A, B = model.react_step(A, B, th, sigma, dt)
            A = diffuse(torch.clamp(A, min=0.0, max=cfg.a_max), mult_A)
            B = diffuse(torch.clamp(B, min=1e-6, max=cfg.a_max), mult_B)
            A = torch.clamp(A, min=0.0)
            B = torch.clamp(B, min=1e-6)
            if hormone:
                C = model.hormone_step(C, A.mean(1, keepdim=True), th, dt)
                th["C"] = C
        if r >= cfg.burn_rows:
            out[:, r - cfg.burn_rows] = A
            if hormone:
                c_trace[:, r - cfg.burn_rows] = C[:, 0]
    finite = torch.isfinite(out).all(dim=(1, 2))
    blown = (out >= cfg.a_max * 0.999).any(dim=(1, 2))
    ok = ok & finite & ~blown
    info = {"n_sub": n_sub, "n_req": n_req, "A_hss": A0[:, 0], "B_hss": B0[:, 0]}
    if hormone:
        info["C"] = c_trace
    return out, ok, info


def pattern_score(A_rows: torch.Tensor) -> torch.Tensor:
    """Relative spatio-temporal variability, std/mean, of the last half of the run.

    Used to decide whether a run produced a visible pattern (the photos only
    contain patterned shells, so the effective prior is conditioned on this).
    """
    x = A_rows[:, A_rows.shape[1] // 2:]
    m = x.mean(dim=(1, 2))
    s = x.std(dim=(1, 2))
    return s / (m.abs() + 1e-8)


def estimate_cost(n_req: torch.Tensor, cfg: SimConfig = SimConfig()) -> float:
    """Cell-updates for one batch (for planning)."""
    return float(n_req.max()) * (cfg.burn_rows + cfg.n_rows) * cfg.n_cells * n_req.numel()


__all__ = ["SimConfig", "simulate", "pattern_score", "required_substeps", "dt_max", "estimate_cost",
           "diffuse", "neumann_eigs"]
_ = math
