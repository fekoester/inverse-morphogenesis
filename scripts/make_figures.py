#!/usr/bin/env python
"""Regenerate the README/docs figures in docs/figures/ (CPU, ~1 min).

  python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from morpho.models import MODELS, SimNuisancePrior  # noqa: E402
from morpho.pngio import save_png, tile  # noqa: E402
from morpho.render import RenderConfig, render, to_bank_uint8  # noqa: E402
from morpho.simulate import SimConfig, pattern_score, required_substeps, simulate  # noqa: E402


def patterned_fields(model, n_want=16, n_draw=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    th = MODELS[model].prior.sample_log10(n_draw, generator=g)
    nu = SimNuisancePrior().sample(n_draw, generator=g)
    order = torch.argsort(required_substeps(th, nu))
    keep = []
    for ch in order.split(128):
        A, ok, _ = simulate(model, th[ch], {k: v[ch] for k, v in nu.items()}, SimConfig(), generator=g)
        sel = ok & (pattern_score(A) > 0.05)
        keep.append(A[sel])
        if sum(len(k) for k in keep) >= n_want:
            break
    return torch.cat(keep)[:n_want]


def main():
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for m in ("ai", "as"):
        A = patterned_fields(m)
        u8 = to_bank_uint8(A)
        small = F.avg_pool2d(u8.float()[:, None] / 255, 2)[:, 0]          # 64 x 128
        save_png(out / f"clean_{m}.png", tile(small.numpy(), 4))
        raw = render(u8[:8], RenderConfig(out_size=96), generator=torch.Generator().manual_seed(1),
                     return_raw=True)[:, 0]
        save_png(out / f"rendered_{m}.png", tile(raw.numpy(), 8))
        print("wrote", m)


if __name__ == "__main__":
    main()
