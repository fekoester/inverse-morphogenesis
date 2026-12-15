#!/usr/bin/env python
"""Time-step convergence of the bank's accept/reject decision.

Simulates the same prior draws (same seeds) at the bank's time step and at
dt / --factor, and reports how often "patterned" flips, broken down by the
linear-stability regime. A large flip rate means the bank contains
discretisation artifacts.

  python scripts/check_convergence.py --model as --n 1536
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import morpho.simulate as S  # noqa: E402
from morpho.models import MODELS, SimNuisancePrior  # noqa: E402
from morpho.simulate import SimConfig, pattern_score, required_substeps, simulate  # noqa: E402
from morpho.stability import stability_summary  # noqa: E402


def scores(model, th, nu, factor, batch):
    c0 = S.C_REAC
    S.C_REAC = c0 / factor
    try:
        cfg = SimConfig(max_substeps=200 * factor)
        order = torch.argsort(required_substeps(th, nu))
        s = np.full(len(th), np.nan)
        for c, ch in enumerate(order.split(batch)):
            A, ok, _ = simulate(model, th[ch], {k: v[ch] for k, v in nu.items()}, cfg,
                                generator=torch.Generator().manual_seed(c))
            v = pattern_score(A).numpy()
            v[~ok.numpy()] = np.nan
            s[ch.numpy()] = v
    finally:
        S.C_REAC = c0
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="as")
    ap.add_argument("--n", type=int, default=1536)
    ap.add_argument("--factor", type=int, default=8)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    g = torch.Generator().manual_seed(a.seed)
    th = MODELS[a.model].prior.sample_log10(a.n, generator=g)
    nu = SimNuisancePrior.for_model(MODELS[a.model]).sample(a.n, generator=g)
    reg = stability_summary(a.model, th)["regime"].numpy()
    s1, sf = scores(a.model, th, nu, 1, a.batch), scores(a.model, th, nu, a.factor, a.batch)
    p1, pf = s1 > a.thr, sf > a.thr
    rep = {"model": a.model, "n": a.n, "acc@dt": float(p1.mean()), f"acc@dt/{a.factor}": float(pf.mean()),
           "spurious (pat@dt only)": int((p1 & ~pf).sum()), "missed (pat@fine only)": int((~p1 & pf).sum())}
    for k, nm in enumerate(["stable", "turing", "hopf"]):
        m = reg == k
        both = m & p1 & pf
        rep[nm] = {"n": int(m.sum()), "pat@dt": int((m & p1).sum()), "pat@fine": int((m & pf).sum()),
                   "median |log score ratio|": float(np.median(np.abs(np.log(s1[both] / sf[both]))))
                   if both.any() else None}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
