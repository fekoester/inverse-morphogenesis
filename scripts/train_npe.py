#!/usr/bin/env python
"""Train neural posterior estimation q(theta | image) on a simulation bank.

Loss: L(phi) = - E_{theta, xi, x} log q_phi(z(theta) | render(x, xi)),
which is minimised by q_phi = p(theta | x) (with the "patterned" prior, see README).
Nuisance rendering is re-drawn for every batch.

The last --val-shards shards of the bank are held out (validation NLL here,
SBC/TARP in eval_calibration.py).

  python scripts/train_npe.py --bank bank --model ai --steps 100000 --out runs/ai_v1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.bank import Bank  # noqa: E402
from morpho.encoder import NPE  # noqa: E402
from morpho.render import RenderConfig, render, standardize  # noqa: E402


def null_images(x, g):
    """Images statistically independent of the theta they are paired with (x: standardized (b,1,H,W)).
    Half: Fourier phases of a *different* sample randomised (keeps a realistic spectrum, kills all structure).
    Half: Gaussian random fields with power ~ |k|^-beta, beta ~ U(1, 3)."""
    b, _, H, W = x.shape
    dev = x.device
    perm = torch.randperm(b, generator=g, device=dev)
    F = torch.fft.fft2(x[perm])
    ph = torch.rand(F.shape, generator=g, device=dev) * 2 * math.pi
    pr = torch.fft.ifft2(F.abs() * torch.exp(1j * ph)).real
    ky = torch.fft.fftfreq(H, device=dev)[:, None]
    kx = torch.fft.fftfreq(W, device=dev)[None, :]
    k = torch.sqrt(kx ** 2 + ky ** 2).clamp_min(1.0 / max(H, W))
    beta = 1 + 2 * torch.rand(b, 1, 1, 1, generator=g, device=dev)
    wn = torch.randn(x.shape, generator=g, device=dev)
    pl = torch.fft.ifft2(torch.fft.fft2(wn) * k ** (-beta / 2)).real
    use_pr = (torch.rand(b, 1, 1, 1, generator=g, device=dev) < 0.5)
    return standardize(torch.where(use_pr, pr, pl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="bank")
    ap.add_argument("--model", default="ai")
    ap.add_argument("--out", default="runs/npe")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--val-shards", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=4096)
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--enc-width", type=int, default=64)
    ap.add_argument("--ctx-dim", type=int, default=128)
    ap.add_argument("--flow-layers", type=int, default=8)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the encoder")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-vram-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--render", choices=["v1", "v2"], default="v1",
                    help="nuisance renderer: v1 (original) or v2 (photo-matched, see RenderConfig.v2)")
    ap.add_argument("--init", default="", help="initialise the network weights from this checkpoint (fine-tuning)")
    ap.add_argument("--init-encoder-only", action="store_true",
                    help="with --init: load only the image encoder (the flow may have another dimension)")
    ap.add_argument("--null-frac", type=float, default=0.0,
                    help="outlier exposure: fraction of each batch replaced by images independent of theta "
                         "(phase-randomised other samples / power-law noise); their Bayes-optimal posterior is the prior")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.max_vram_frac)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    full = Bank(a.bank, a.model)
    n_sh = len(full.fields)
    if n_sh <= a.val_shards:
        raise SystemExit(f"need more than {a.val_shards} shards (have {n_sh})")
    train = Bank(a.bank, a.model, shards=list(range(n_sh - a.val_shards)))
    val = Bank(a.bank, a.model, shards=list(range(n_sh - a.val_shards, n_sh)))
    prior = train.prior
    D = prior.dim
    rcfg = RenderConfig.v2(out_size=a.img) if a.render == "v2" else RenderConfig(out_size=a.img)
    print(f"train {len(train)}  val {len(val)}  params {prior.names}", flush=True)

    net = NPE(D, a.ctx_dim, a.enc_width, a.flow_layers, a.bins).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"NPE parameters: {n_par / 1e6:.1f}M", flush=True)
    if a.init:
        sd = torch.load(a.init, map_location=dev, weights_only=False)["net"]
        if a.init_encoder_only:   # e.g. a different model's network: reuse the image encoder only
            sd = {k: v for k, v in sd.items() if k.startswith("encoder.")}
        missing, unexpected = net.load_state_dict(sd, strict=not a.init_encoder_only)
        print(f"initialised from {a.init} ({len(sd)} tensors; {len(missing)} left at random init)", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    start = 0
    best = float("inf")
    ck = out / "last.pt"
    if a.resume and ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        start, best = s["step"], s["best"]
        print(f"resumed at step {start}", flush=True)

    # fixed validation set (fixed nuisance draws)
    vg = torch.Generator(device=dev).manual_seed(12345)
    vidx = np.random.RandomState(1).choice(len(val), size=min(a.n_val, len(val)), replace=False)

    def validate():
        net.eval()
        tot, n = 0.0, 0
        g = torch.Generator(device=dev).manual_seed(12345)
        with torch.no_grad():
            for ch in np.array_split(vidx, max(1, len(vidx) // a.batch)):
                f, th = val.get(ch)
                x = render(f.to(dev), rcfg, generator=g)
                z = prior.to_unit(th.to(dev))
                lp = net.log_prob(z, x)
                tot += lp.sum().item()
                n += len(ch)
        net.train()
        return -tot / n

    cfg_dump = vars(a) | {"param_names": prior.names, "prior_lo": prior.lo, "prior_hi": prior.hi,
                          "render": vars(rcfg), "n_params": n_par}
    (out / "config.json").write_text(json.dumps(cfg_dump, indent=2, default=str))
    log = open(out / "log.csv", "a")
    if start == 0:
        log.write("step,lr,train_nll,val_nll,sec\n")

    rng = np.random.default_rng(a.seed + start)
    g = torch.Generator(device=dev).manual_seed(a.seed + start)
    t0 = time.time()
    run = 0.0
    net.train()
    for step in range(start, a.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        idx = rng.integers(0, len(train), size=a.batch)
        f, th = train.get(idx)
        x = render(f.to(dev, non_blocking=True), rcfg, generator=g)
        z = prior.to_unit(th.to(dev))
        if a.null_frac > 0:
            m = torch.rand(len(x), generator=g, device=dev) < a.null_frac
            if m.any():
                x = torch.where(m[:, None, None, None], null_images(x, g), x)
        if a.amp and dev.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctx = net.encoder(x)
            lp = net.flow.log_prob_z(z, ctx.float())
        else:
            lp = net.log_prob(z, x)
        loss = -lp.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if step > start else loss.item()
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            v = validate()
            el = time.time() - t0
            log.write(f"{step + 1},{lr_at(step):.3e},{run:.4f},{v:.4f},{el:.0f}\n")
            log.flush()
            print(f"step {step + 1}: train {run:.3f}  val {v:.3f}  lr {lr_at(step):.2e}  {el:.0f}s",
                  flush=True)
            state = {"net": net.state_dict(), "opt": opt.state_dict(), "step": step + 1,
                     "best": min(best, v), "config": cfg_dump}
            torch.save(state, ck)
            if v < best:
                best = v
                torch.save(state, out / "best.pt")
    _ = vg


if __name__ == "__main__":
    main()
