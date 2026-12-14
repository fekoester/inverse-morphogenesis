#!/usr/bin/env python
"""Quick throughput benchmark: simulator, renderer, NPE train step. Use it to
pick --batch sizes and to estimate bank/training wall time on a given GPU.

  python scripts/benchmark.py --device cuda
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.encoder import NPE  # noqa: E402
from morpho.models import MODELS, SimNuisancePrior  # noqa: E402
from morpho.render import RenderConfig, render, to_bank_uint8  # noqa: E402
from morpho.simulate import SimConfig, required_substeps, simulate  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", default="ai")
    ap.add_argument("--sim-batch", type=int, default=2048)
    ap.add_argument("--train-batch", type=int, default=256)
    ap.add_argument("--max-vram-frac", type=float, default=0.5)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.max_vram_frac)
        print(torch.cuda.get_device_name(0))
    g = torch.Generator().manual_seed(0)
    m = MODELS[a.model]
    th = m.prior.sample_log10(a.sim_batch * 4, generator=g)
    nu = SimNuisancePrior().sample(a.sim_batch * 4, generator=g)
    nreq = required_substeps(th, nu)
    order = torch.argsort(nreq)
    # a median-stiffness chunk
    ch = order[len(order) // 2 - a.sim_batch // 2: len(order) // 2 + a.sim_batch // 2]
    th_c = th[ch].to(dev)
    nu_c = {k: v[ch].to(dev) for k, v in nu.items()}
    simulate(a.model, th_c[:64], {k: v[:64] for k, v in nu_c.items()}, SimConfig())  # warm-up
    sync(dev)
    t = time.time()
    A, ok, info = simulate(a.model, th_c, nu_c, SimConfig())
    sync(dev)
    dt = time.time() - t
    print(f"simulate: {a.sim_batch} sims, n_sub={info['n_sub']}, {dt:.2f}s -> {a.sim_batch / dt:.0f} sims/s "
          f"(median-stiffness chunk; overall rate is lower because of the stiff tail)")
    u8 = to_bank_uint8(A[: a.train_batch])
    sync(dev)
    t = time.time()
    for _ in range(10):
        x = render(u8, RenderConfig())
    sync(dev)
    print(f"render: {(time.time() - t) / 10 * 1000:.1f} ms per batch of {a.train_batch}")
    net = NPE(5).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4)
    z = torch.rand(a.train_batch, 5, device=dev) * 2 - 1
    for i in range(13):
        if i == 3:
            sync(dev)
            t = time.time()
        loss = -net.log_prob(z, x).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sync(dev)
    print(f"train step: {(time.time() - t) / 10 * 1000:.0f} ms (batch {a.train_batch}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params)")
    if dev.type == "cuda":
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
