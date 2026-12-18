#!/usr/bin/env python
"""Calibration and recovery of a trained NPE on held-out simulations.

Reports (JSON + PNG):
  - SBC rank histograms per parameter (chi^2, KS)
  - TARP expected-coverage curve (joint calibration)
  - marginal central-interval coverage at 50/68/90/95%
  - recovery: posterior mean vs truth, R^2, posterior contraction
        c_i = 1 - Var_post(theta_i) / Var_prior(theta_i)
    split by the linear-stability regime of the true parameters
  - the same for the identifiable-combination check: correlation matrix of
    posterior draws (ridges show up as |corr| -> 1)

  python scripts/eval_calibration.py --run runs/ai_v1 --bank bank --n-obs 1000 --n-post 1000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.bank import Bank  # noqa: E402
from morpho.calibration import coverage_hpd_marginal, sbc_ranks, sbc_stats, tarp  # noqa: E402
from morpho.encoder import NPE  # noqa: E402
from morpho.plot import bars, curve, hstack, scatter  # noqa: E402
from morpho.pngio import save_png  # noqa: E402
from morpho.render import RenderConfig, render  # noqa: E402

REGIMES = {0: "stable", 1: "turing", 2: "hopf", 3: "other"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--bank", default="bank")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--n-obs", type=int, default=1000)
    ap.add_argument("--n-post", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-vram-frac", type=float, default=0.5)
    a = ap.parse_args()

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.max_vram_frac)
    run = Path(a.run)
    st = torch.load(run / a.ckpt, map_location=dev, weights_only=False)
    c = st["config"]
    full = Bank(a.bank, c["model"])
    n_sh = len(full.fields)
    val = Bank(a.bank, c["model"], shards=list(range(n_sh - c["val_shards"], n_sh)))
    prior = val.prior
    D = prior.dim
    net = NPE(D, c["ctx_dim"], c["enc_width"], c["flow_layers"], c["bins"]).to(dev)
    net.load_state_dict(st["net"])
    net.eval()
    # Render held-out sims with the run's own nuisance renderer (v1 runs stored no renderer).
    rc = c.get("render", "v1")
    if isinstance(rc, dict):
        rcfg = RenderConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in rc.items()})
    else:
        rcfg = RenderConfig.named(rc, out_size=c["img"])

    rs = np.random.RandomState(7)
    idx = rs.choice(len(val), size=min(a.n_obs, len(val)), replace=False)
    g = torch.Generator(device=dev).manual_seed(777)
    Z_true, Z_post = [], []
    for ch in np.array_split(idx, max(1, len(idx) // a.chunk)):
        f, th = val.get(ch)
        x = render(f.to(dev), rcfg, generator=g)
        with torch.no_grad():
            Z_post.append(net.sample(a.n_post, x).cpu())   # (L, b, D)
        Z_true.append(prior.to_unit(th).cpu())
    zt = torch.cat(Z_true)                 # (n, D)
    zp = torch.cat(Z_post, dim=1)          # (L, n, D)
    regime = val.stab["regime"][idx]

    ranks = sbc_ranks(zp, zt)
    sbc = sbc_stats(ranks, a.n_post)
    alpha, ecp = tarp(zp, zt)
    cov = coverage_hpd_marginal(zp, zt)
    mean = zp.mean(0)
    var_post = zp.var(0)
    var_prior = 1 / 3  # uniform on [-1, 1]
    res = {"param_names": list(prior.names), "n_obs": int(len(idx)), "n_post": a.n_post,
           "sbc": sbc, "tarp": {"alpha": alpha.tolist(), "ecp": ecp.tolist(),
                                 "max_abs_dev": float(np.max(np.abs(ecp - alpha)))},
           "coverage": {str(k): v.tolist() for k, v in cov.items()}, "by_regime": {}}

    def recovery(mask):
        if mask.sum() < 5:
            return None
        r2 = 1 - ((mean[mask] - zt[mask]) ** 2).mean(0) / zt[mask].var(0).clamp(min=1e-8)
        contr = 1 - (var_post[mask] / var_prior).mean(0)
        return {"n": int(mask.sum()), "r2": r2.tolist(), "contraction": contr.tolist()}

    res["recovery_all"] = recovery(torch.ones(len(idx), dtype=torch.bool))
    for k, name in REGIMES.items():
        res["by_regime"][name] = recovery(regime == k)
    # posterior correlation structure (median over observations)
    zc = zp - zp.mean(0, keepdim=True)
    cov_m = torch.einsum("lni,lnj->nij", zc, zc) / (zp.shape[0] - 1)
    sd = torch.sqrt(torch.diagonal(cov_m, dim1=1, dim2=2))
    corr = cov_m / (sd[:, :, None] * sd[:, None, :] + 1e-12)
    res["posterior_corr_median"] = corr.median(0).values.tolist()
    res["posterior_abs_corr_median"] = corr.abs().median(0).values.tolist()

    (run / "calibration.json").write_text(json.dumps(res, indent=2))
    # per-observation arrays for plotting (unit-box coordinates z in [-1, 1])
    np.savez_compressed(run / "calibration.npz", z_true=zt.numpy(), z_mean=mean.numpy(),
                        z_std=var_post.sqrt().numpy(), ranks=ranks.numpy(), regime=np.asarray(regime),
                        param_names=np.array(prior.names), n_post=a.n_post)
    exp = len(idx) / 20
    save_png(run / "sbc_ranks.png", hstack([bars(s["hist"], expected=exp) for s in sbc]))
    save_png(run / "tarp.png", curve(alpha, ecp))
    save_png(run / "recovery.png", hstack([scatter(zt[:, i], mean[:, i], -1, 1) for i in range(D)]))

    print(json.dumps({"tarp_max_dev": res["tarp"]["max_abs_dev"],
                      "sbc_chi2": [round(s["chi2"], 1) for s in sbc],
                      "cov90": [round(v, 3) for v in cov[0.9].tolist()],
                      "r2": [round(v, 3) for v in res["recovery_all"]["r2"]],
                      "contraction": [round(v, 3) for v in res["recovery_all"]["contraction"]]},
                     indent=1))


if __name__ == "__main__":
    main()
