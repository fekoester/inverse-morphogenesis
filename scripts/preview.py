#!/usr/bin/env python
"""Save PNG mosaics: clean bank fields and rendered (nuisance-randomised) images.

  python scripts/preview.py --bank bank --model ai --n 48 --out out/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.bank import Bank  # noqa: E402
from morpho.pngio import save_png, tile  # noqa: E402
from morpho.render import RenderConfig, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="bank")
    ap.add_argument("--model", default="ai")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    b = Bank(a.bank, a.model)
    idx = np.random.RandomState(a.seed).choice(len(b), size=min(a.n, len(b)), replace=False)
    f, th = b.get(idx)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    save_png(Path(a.out) / f"bank_{a.model}_clean.png", tile(f.numpy() / 255.0, 8))
    g = torch.Generator().manual_seed(a.seed)
    raw = render(f, RenderConfig(), generator=g, return_raw=True)[:, 0].numpy()
    save_png(Path(a.out) / f"bank_{a.model}_rendered.png", tile(raw, 8))
    regime = b.stab["regime"][idx].numpy()
    print("regimes of previewed samples:", np.bincount(regime, minlength=4).tolist())
    print("acceptance (patterned / simulated):", round(len(b) / b.n_simulated, 3))


if __name__ == "__main__":
    main()
