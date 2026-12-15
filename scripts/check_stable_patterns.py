#!/usr/bin/env python
"""Why do linearly *stable* parameter draws produce patterns?

Draws AS (or AI) parameters from the prior and keeps runs that are patterned
although the homogeneous steady state (HSS) is linearly stable. Each kept draw
is then re-simulated under interventions that separate three mechanisms:

  imprint    frozen source noise sigma(x) = 1 + delta*eta(x), amplified near a fold
             -> pattern vanishes with delta = 0; static in time; correlates with eta
  transient  the initial kick has not decayed yet (slow relaxation, small rho)
             -> pattern vanishes with a longer burn-in; predicted by ic_amp*exp(max_re*T)
  bistable   finite-amplitude (subcritical) branch coexisting with the stable HSS
             -> survives the longer burn-in and delta = 0, dies with a tiny kick

  python scripts/check_stable_patterns.py --model as --n-draw 16384 --out runs/check_stable_as
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.models import MODELS, SimNuisancePrior  # noqa: E402
from morpho.simulate import SimConfig, neumann_eigs, pattern_score, required_substeps, simulate  # noqa: E402
from morpho.stability import stability_summary  # noqa: E402


def run(model, th, nu, cfg, seed, batch=256):
    """Simulate in stiffness-sorted chunks with a known seed per chunk; also return eta."""
    n = th.shape[0]
    A_out = torch.empty(n, cfg.n_rows, cfg.n_cells)
    ok_out = torch.zeros(n, dtype=torch.bool)
    eta_out = torch.empty(n, cfg.n_cells)
    order = torch.argsort(required_substeps(th, nu))
    for c, ch in enumerate(order.split(batch)):
        s = seed * 1000 + c
        A, ok, _ = simulate(model, th[ch], {k: v[ch] for k, v in nu.items()}, cfg,
                            generator=torch.Generator().manual_seed(s))
        eta = torch.rand(len(ch), cfg.n_cells, generator=torch.Generator().manual_seed(s)) - 0.5
        A_out[ch], ok_out[ch], eta_out[ch] = A, ok, eta
    return A_out, ok_out, eta_out


def static_ratio(A):
    """Temporal over spatial variability in the 2nd half: ~0 for a frozen (imprinted) profile."""
    x = A[:, A.shape[1] // 2:]
    return x.std(dim=1).mean(dim=1) / (x.mean(dim=1).std(dim=1) + 1e-12)


def eta_corr(A, eta, h):
    """Max |corr| between the time-mean profile and eta smoothed over a few diffusion lengths."""
    prof = A[:, A.shape[1] // 2:].mean(dim=1)
    prof = prof - prof.mean(dim=1, keepdim=True)
    best = torch.zeros(A.shape[0])
    for ell in (0.0, 0.5, 1.0, 2.0, 4.0):           # in activator diffusion lengths
        lam = neumann_eigs(eta.shape[1], h)         # (b, N+1)
        mult = torch.exp(-(ell ** 2) * lam)
        ext = torch.cat([eta, torch.flip(eta, dims=[1])], dim=1)
        e = torch.fft.irfft(torch.fft.rfft(ext, dim=1) * mult, n=2 * eta.shape[1], dim=1)[:, :eta.shape[1]]
        e = e - e.mean(dim=1, keepdim=True)
        c = (prof * e).sum(1) / (prof.norm(dim=1) * e.norm(dim=1) + 1e-12)
        best = torch.maximum(best, c.abs())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="as")
    ap.add_argument("--n-draw", type=int, default=16384)
    ap.add_argument("--max-keep", type=int, default=768)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--burn-factor", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="runs/check_stable")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig()
    model = MODELS[a.model]

    g = torch.Generator().manual_seed(a.seed)
    th = model.prior.sample_log10(a.n_draw, generator=g)
    nu = SimNuisancePrior.for_model(model).sample(a.n_draw, generator=g)
    st = stability_summary(a.model, th)
    stable = st["regime"] == 0
    th, nu = th[stable], {k: v[stable] for k, v in nu.items()}
    st = {k: v[stable] for k, v in st.items()}
    print(f"{int(stable.sum())} of {a.n_draw} draws have a linearly stable HSS", flush=True)

    A, ok, eta = run(a.model, th, nu, cfg, seed=1)
    sc = pattern_score(A)
    pat = ok & (sc > a.thr)
    print(f"patterned among stable: {int(pat.sum())} ({pat.float().mean():.3f})", flush=True)
    idx = torch.nonzero(pat)[:, 0][: a.max_keep]
    th, nu = th[idx], {k: v[idx] for k, v in nu.items()}
    st = {k: v[idx] for k, v in st.items()}
    base = {"A": A[idx], "eta": eta[idx], "score": sc[idx]}

    conds = {
        "no_noise": (dict(delta=0.0), cfg),
        "tiny_kick": (dict(ic_amp=0.01), cfg),
        "no_noise_tiny_kick": (dict(delta=0.0, ic_amp=0.01), cfg),
        "long_burn": ({}, replace(cfg, burn_rows=cfg.burn_rows * a.burn_factor)),
        "long_burn_no_noise": (dict(delta=0.0), replace(cfg, burn_rows=cfg.burn_rows * a.burn_factor)),
    }
    res = {}
    for name, (over, c) in conds.items():
        nu_c = {k: (torch.full_like(v, over[k]) if k in over else v) for k, v in nu.items()}
        Ac, okc, _ = run(a.model, th, nu_c, c, seed=1)          # same seeds -> same eta and kick shape
        res[name] = {"score": pattern_score(Ac), "ok": okc}
        print(f"{name:20s} still patterned: {((pattern_score(Ac) > a.thr) & okc).float().mean():.3f}", flush=True)

    # transient prediction: amplitude left of the kick at the start of the scored window
    T = (cfg.burn_rows + cfg.n_rows / 2) * nu["dt_row"][:, 0]
    pred_amp = nu["ic_amp"][:, 0] * torch.exp(st["max_re"] * T)

    stat = static_ratio(base["A"]); corr = eta_corr(base["A"], base["eta"], nu["h"])
    keep = lambda r: ((r["score"] > a.thr) & r["ok"]).numpy()
    np.savez_compressed(out / "check.npz", log10_theta=th.numpy(), **{f"nu_{k}": v[:, 0].numpy() for k, v in nu.items()},
                        max_re=st["max_re"].numpy(), n_roots=st["n_roots"].numpy(), score=base["score"].numpy(),
                        static=stat.numpy(), eta_corr=corr.numpy(), pred_amp=pred_amp.numpy(),
                        **{f"pat_{k}": keep(v) for k, v in res.items()},
                        **{f"score_{k}": v["score"].numpy() for k, v in res.items()})
    # mosaic material: a few examples, uint8, half resolution
    sel = torch.linspace(0, len(idx) - 1, 12).long()
    np.save(out / "examples_base.npy", base["A"][sel].numpy())
    summary = {k: float(np.mean(keep(v))) for k, v in res.items()}
    summary.update(n_stable=int(stable.sum()), n_patterned=int(pat.sum()), n_checked=len(idx))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
