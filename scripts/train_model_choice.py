#!/usr/bin/env python
"""Amortised Bayesian model choice: train a classifier p_phi(M | x) on rendered simulations of K models.

With balanced classes, the cross-entropy minimiser is the model posterior under equal prior odds:
    p_phi(M_k | x) -> p(x | M_k) / sum_j p(x | M_j),
where each evidence p(x | M) = int p(x | theta, xi, M) p(theta | M) p(xi | M) dtheta dxi integrates over that model's
parameter prior, its simulator nuisances and the renderer nuisances (as in the NPE, the "patterned" prior of each bank).
The logit difference is the log Bayes factor.

Outlier exposure: a fraction --null-frac of each batch is replaced by images independent of the model
(phase-randomised samples / power-law noise, as in train_npe.py) with the uniform target 1/K, so images that carry no
model information are pushed to the prior odds instead of an arbitrary confident answer.

A class may be a slice of one bank in photo scale: "mk@-0.7:0,mk@0:0.5" trains a detector of log10 h within mk
(diagnostic: does an image look like a scale that only one model's prior covers?).

A class may also be a transposed copy of a bank ("mk~T"): the rendered image with space and time axes exchanged.
With classes {ai, ai~T, mk, mk~T} the logits z decompose the evidence into an orientation-free part
LSE(z_mk, z_mk~T) - LSE(z_ai, z_ai~T) and an axis-specific part (z_mk - z_mk~T) - (z_ai - z_ai~T) = log B(x) - log B(x^T).
--p-vflip randomises the growth direction (time reversal) as a nuisance, for data whose time sign is not identified.

--h-match restricts every bank to the intersection of the models' photo-scale (log10 h) ranges, so that the class
cannot be read off the pattern scale alone (the mk bank was drawn with a wider h range).

  python scripts/train_model_choice.py --bank bank --models ai,mk --steps 8000 --render v2 --null-frac 0.15 \
      --init runs/ai_oe_r2/best.pt --out runs/mc_v1
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from morpho.bank import Bank  # noqa: E402
from morpho.encoder import ResNetEncoder  # noqa: E402
from morpho.render import RenderConfig, render  # noqa: E402
from train_npe import null_images  # noqa: E402


class ModelChoice(nn.Module):
    def __init__(self, n_models, ctx_dim=128, enc_width=64):
        super().__init__()
        self.encoder = ResNetEncoder(out_dim=ctx_dim, width=enc_width)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(ctx_dim, n_models))

    def forward(self, x):
        return self.head(self.encoder(x))


def bank_log10_h(bank: Bank, root, model, shards):
    paths = sorted((Path(root) / model).glob("meta_*.pt"))
    paths = [p for p in paths if ".tmp" not in p.name]
    paths = [paths[i] for i in shards]
    return torch.cat([torch.load(p, weights_only=False)["nuis"]["h"].reshape(-1) for p in paths]).log10().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="bank")
    ap.add_argument("--models", default="ai,mk", help='comma list; "model@lo:hi" keeps only lo <= log10 h < hi')
    ap.add_argument("--out", default="runs/mc")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=2048, help="per model")
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--enc-width", type=int, default=64)
    ap.add_argument("--ctx-dim", type=int, default=128)
    ap.add_argument("--render", choices=["v1", "v2"], default="v2")
    ap.add_argument("--null-frac", type=float, default=0.15)
    ap.add_argument("--h-match", action="store_true")
    ap.add_argument("--p-vflip", type=float, default=None, help="override the renderer's time-reversal probability")
    ap.add_argument("--init", default="", help="initialise the image encoder from this checkpoint")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-vram-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.max_vram_frac)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = a.models.split(",")
    K = len(models)
    rcfg = RenderConfig.v2(out_size=a.img) if a.render == "v2" else RenderConfig(out_size=a.img)
    if a.p_vflip is not None:
        rcfg = dataclasses.replace(rcfg, p_vflip=a.p_vflip)
    transpose = [m.partition("~")[2] == "T" for m in models]

    tr, va, tr_idx, va_idx = [], [], [], []
    hs = {}
    base = {}
    for m in models:
        bm, _, rng_s = m.partition("~")[0].partition("@")
        slo, shi = (float(v) for v in rng_s.split(":")) if rng_s else (-np.inf, np.inf)
        n_sh = len(Bank(a.bank, bm).fields)
        sh_tr, sh_va = list(range(n_sh - 1)), [n_sh - 1]
        tr.append(Bank(a.bank, bm, shards=sh_tr))
        va.append(Bank(a.bank, bm, shards=sh_va))
        htr, hva = bank_log10_h(tr[-1], a.bank, bm, sh_tr), bank_log10_h(va[-1], a.bank, bm, sh_va)
        hs[m] = (htr, hva)
        base[m] = ((htr >= slo) & (htr < shi), (hva >= slo) & (hva < shi))
    lo = max(min(h[0][base[m][0]].min(), h[1][base[m][1]].min()) for m, h in hs.items())
    hi = min(max(h[0][base[m][0]].max(), h[1][base[m][1]].max()) for m, h in hs.items())
    for m in models:
        htr, hva = hs[m]
        keep_tr = base[m][0] & ((htr >= lo) & (htr <= hi) if a.h_match else True)
        keep_va = base[m][1] & ((hva >= lo) & (hva <= hi) if a.h_match else True)
        tr_idx.append(np.flatnonzero(keep_tr))
        va_idx.append(np.flatnonzero(keep_va))
        print(f"{m}: train {len(tr_idx[-1])} / {len(htr)}  val {len(va_idx[-1])} / {len(hva)}"
              f"  log10 h in [{htr[keep_tr].min():.2f}, {htr[keep_tr].max():.2f}]", flush=True)

    net = ModelChoice(K, a.ctx_dim, a.enc_width).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location=dev, weights_only=False)["net"]
        sd = {k: v for k, v in sd.items() if k.startswith("encoder.")}
        missing, _ = net.load_state_dict(sd, strict=False)
        print(f"encoder initialised from {a.init} ({len(sd)} tensors; {len(missing)} at random init)", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    # fixed validation set: n_val per model, fixed render draws
    vsel = [np.random.RandomState(1 + k).choice(va_idx[k], size=min(a.n_val, len(va_idx[k])), replace=False)
            for k in range(K)]

    def validate():
        net.eval()
        g = torch.Generator(device=dev).manual_seed(12345)
        P, Y = [], []
        with torch.no_grad():
            for k in range(K):
                for ch in np.array_split(vsel[k], max(1, len(vsel[k]) // 256)):
                    f, _ = va[k].get(ch)
                    xv = render(f.to(dev), rcfg, generator=g)
                    P.append(F.softmax(net(xv.transpose(-1, -2) if transpose[k] else xv), -1).cpu())
                    Y.append(torch.full((len(ch),), k))
        net.train()
        P, Y = torch.cat(P), torch.cat(Y)
        ce = -torch.log(P[torch.arange(len(Y)), Y].clamp_min(1e-12)).mean().item()
        acc = (P.argmax(1) == Y).float().mean().item()
        conf = P.max(1).values
        bins = torch.clamp((conf * 10).long(), max=9)
        ece = sum(((bins == b).float().mean() * ((P.argmax(1) == Y)[bins == b].float().mean() - conf[bins == b].mean()).abs()).item()
                  for b in range(10) if (bins == b).any())
        return ce, acc, ece

    cfg_dump = vars(a) | {"model_names": models, "h_range": [float(lo), float(hi)], "render_cfg": vars(rcfg)}
    (out / "config.json").write_text(json.dumps(cfg_dump, indent=2, default=str))
    log = open(out / "log.csv", "w")
    log.write("step,lr,train_ce,val_ce,val_acc,val_ece,sec\n")
    rng = np.random.default_rng(a.seed)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    best, run, t0 = float("inf"), 0.0, time.time()
    per = a.batch // K
    for step in range(a.steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        xs, ys = [], []
        for k in range(K):
            f, _ = tr[k].get(np.sort(rng.choice(tr_idx[k], size=per)))
            xk = render(f.to(dev, non_blocking=True), rcfg, generator=g)
            xs.append(xk.transpose(-1, -2).contiguous() if transpose[k] else xk)
            ys.append(F.one_hot(torch.full((per,), k, device=dev), K).float())
        x, y = torch.cat(xs), torch.cat(ys)
        if a.null_frac > 0:
            m = torch.rand(len(x), generator=g, device=dev) < a.null_frac
            if m.any():
                x = torch.where(m[:, None, None, None], null_images(x, g), x)
                y = torch.where(m[:, None], torch.full_like(y, 1.0 / K), y)
        loss = -(y * F.log_softmax(net(x), -1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            ce, acc, ece = validate()
            el = time.time() - t0
            log.write(f"{step + 1},{lr_at(step):.3e},{run:.4f},{ce:.4f},{acc:.4f},{ece:.4f},{el:.0f}\n")
            log.flush()
            print(f"step {step + 1}: train {run:.3f}  val CE {ce:.3f}  acc {acc:.3f}  ECE {ece:.3f}  {el:.0f}s", flush=True)
            state = {"net": net.state_dict(), "step": step + 1, "config": cfg_dump}
            torch.save(state, out / "last.pt")
            if ce < best:
                best = ce
                torch.save(state, out / "best.pt")


if __name__ == "__main__":
    main()
