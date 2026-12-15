#!/usr/bin/env python
"""Probe the mk (3-component, hormone-lifetime) prior: acceptance, regimes and
space-time diagrams of prior draws.

  python scripts/probe_hormone.py --n 1024 --out probe_mk.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morpho.models import MODELS, SimNuisancePrior  # noqa: E402
from morpho.simulate import SimConfig, pattern_score, required_substeps, simulate  # noqa: E402
from morpho.stability import stability_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mk")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--out", default="probe_mk.npz")
    a = ap.parse_args()
    g = torch.Generator().manual_seed(a.seed)
    th = MODELS[a.model].prior.sample_log10(a.n, generator=g)
    nu = SimNuisancePrior.for_model(MODELS[a.model]).sample(a.n, generator=g)
    order = torch.argsort(required_substeps(th, nu))
    cfg = SimConfig()
    res = {k: [] for k in ("idx", "A", "ok", "sc", "C")}
    t0 = time.time()
    for ch in order.split(a.batch):
        nc = {k: v[ch] for k, v in nu.items()}
        A, ok, info = simulate(a.model, th[ch], nc, cfg, generator=torch.Generator().manual_seed(int(ch[0])))
        res["idx"].append(ch.numpy())
        res["A"].append((A / (A.amax((1, 2), keepdim=True) + 1e-9) * 255).byte().numpy())
        res["ok"].append(ok.numpy())
        res["sc"].append(pattern_score(A).numpy())
        res["C"].append(info.get("C", torch.zeros(len(ch), 1)).numpy())
        print(f"{sum(len(x) for x in res['idx'])}/{a.n}  {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate(v) for k, v in res.items()}
    i = out["idx"]
    st = stability_summary(a.model, th[i])
    out.update(log10_theta=th[i].numpy(), regime=st["regime"].numpy(), max_re=st["max_re"].numpy(),
               n_roots=st["n_roots"].numpy(), **{f"nu_{k}": v[i].numpy() for k, v in nu.items()})
    np.savez_compressed(a.out, **out)
    acc = out["ok"] & (out["sc"] > a.thr)
    print(f"{a.model}: ok {out['ok'].mean():.3f}  acceptance {acc.mean():.3f}")
    for r in range(4):
        m = out["regime"] == r
        print(f"  regime {r}: {m.mean():.3f} of draws, acceptance {acc[m].mean() if m.any() else 0:.3f}")


if __name__ == "__main__":
    main()
