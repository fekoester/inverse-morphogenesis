#!/usr/bin/env python
"""Generate a simulation bank: clean space-time fields + parameters + stability labels.

Each shard k writes
  <out>/<model>/fields_k.npy  uint8 (n, rows, cells), memory-mappable
  <out>/<model>/meta_k.pt     log10 theta, nuisance, pattern score, stability summary
Every simulated draw (accepted or not) is also logged in meta 'all_*' so the
acceptance rate (the "patterned" conditioning of the prior) and a regime map
over the full prior box are available later.

Resumable: existing shards are skipped.

  python scripts/make_bank.py --model ai --n-accept 200000 --device cuda --out bank
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.models import INTEGRATOR, MODELS, SimNuisancePrior  # noqa: E402
from morpho.render import to_bank_uint8  # noqa: E402
from morpho.simulate import SimConfig, pattern_score, required_substeps, simulate  # noqa: E402
from morpho.stability import stability_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai", choices=list(MODELS))
    ap.add_argument("--n-accept", type=int, default=200_000)
    ap.add_argument("--shard-size", type=int, default=10_000)
    ap.add_argument("--batch", type=int, default=2048, help="simulations per GPU batch")
    ap.add_argument("--draw", type=int, default=8192, help="prior draws per round (sorted by stiffness)")
    ap.add_argument("--pattern-thr", type=float, default=0.05)
    ap.add_argument("--cells", type=int, default=256)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--burn", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bank")
    ap.add_argument("--log10-h", default="", help='override the photo-scale prior, "lo,hi" (default: the model\'s)')
    ap.add_argument("--name", default="", help="bank subdirectory (default: the model name)")
    ap.add_argument("--max-vram-frac", type=float, default=0.5,
                    help="cap this process's share of VRAM (shared GPU)")
    a = ap.parse_args()

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.max_vram_frac)
    out = Path(a.out) / (a.name or a.model)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig(n_cells=a.cells, n_rows=a.rows, burn_rows=a.burn)
    model = MODELS[a.model]
    nuis_prior = SimNuisancePrior.for_model(model)
    if a.log10_h:
        nuis_prior = dataclasses.replace(nuis_prior, log10_h=tuple(float(v) for v in a.log10_h.split(",")))
        print(f"photo-scale prior overridden: log10 h in {nuis_prior.log10_h}", flush=True)
    n_shards = (a.n_accept + a.shard_size - 1) // a.shard_size

    for k in range(n_shards):
        f_path = out / f"fields_{k:04d}.npy"
        m_path = out / f"meta_{k:04d}.pt"
        if f_path.exists() and m_path.exists():
            print(f"shard {k} exists, skipping", flush=True)
            continue
        g = torch.Generator(device=dev).manual_seed(a.seed * 100_003 + k)
        gcpu = torch.Generator().manual_seed(a.seed * 100_003 + k)
        fields = np.empty((a.shard_size, a.rows, a.cells), dtype=np.uint8)
        keep = {"log10_theta": [], "nuis": {kk: [] for kk in ("h", "dt_row", "delta", "ic_amp")},
                "score": [], "stab": {}}
        all_log = {"log10_theta": [], "score": [], "ok": [], "regime": []}
        n_have = 0
        t0 = time.time()
        n_sim = 0
        while n_have < a.shard_size:
            th = model.prior.sample_log10(a.draw, generator=gcpu).to(dev)
            nu = {kk: v.to(dev) for kk, v in nuis_prior.sample(a.draw, generator=gcpu).items()}
            order = torch.argsort(required_substeps(th, nu))
            for ch in order.split(a.batch):
                th_c = th[ch]
                nu_c = {kk: v[ch] for kk, v in nu.items()}
                A, ok, _ = simulate(a.model, th_c, nu_c, cfg, generator=g)
                sc = pattern_score(A)
                st = stability_summary(a.model, th_c)
                acc = ok & (sc > a.pattern_thr) & torch.isfinite(sc)
                n_sim += len(ch)
                all_log["log10_theta"].append(th_c.cpu())
                all_log["score"].append(sc.cpu())
                all_log["ok"].append(ok.cpu())
                all_log["regime"].append(st["regime"].cpu())
                idx = torch.nonzero(acc)[:, 0]
                idx = idx[: a.shard_size - n_have]
                if len(idx) == 0:
                    continue
                u8 = to_bank_uint8(A[idx]).cpu().numpy()
                fields[n_have:n_have + len(idx)] = u8
                keep["log10_theta"].append(th_c[idx].cpu())
                for kk in keep["nuis"]:
                    keep["nuis"][kk].append(nu_c[kk][idx].cpu())
                keep["score"].append(sc[idx].cpu())
                for kk, v in st.items():
                    keep["stab"].setdefault(kk, []).append(v[idx].cpu())
                n_have += len(idx)
                if n_have >= a.shard_size:
                    break
            rate = n_have / max(n_sim, 1)
            print(f"shard {k}: {n_have}/{a.shard_size} accepted, {n_sim} simulated "
                  f"(acceptance {rate:.2f}), {time.time() - t0:.0f}s", flush=True)
        meta = {
            "model": a.model,
            "param_names": model.prior.names,
            "prior_lo": model.prior.lo, "prior_hi": model.prior.hi,
            "sim_cfg": vars(cfg), "pattern_thr": a.pattern_thr, "integrator": INTEGRATOR, "nuis_prior": dataclasses.asdict(nuis_prior),
            "log10_theta": torch.cat(keep["log10_theta"]),
            "nuis": {kk: torch.cat(v) for kk, v in keep["nuis"].items()},
            "score": torch.cat(keep["score"]),
            "stab": {kk: torch.cat(v) for kk, v in keep["stab"].items()},
            "all": {kk: torch.cat(v) for kk, v in all_log.items()},
            "n_simulated": n_sim,
        }
        np.save(f_path.with_suffix(".tmp.npy"), fields)
        f_path.with_suffix(".tmp.npy").rename(f_path)
        torch.save(meta, m_path)
        print(f"wrote shard {k} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
