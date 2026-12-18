import os, sys
import numpy as np, torch
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk"))
from morpho.bank import Bank
from morpho.render import RenderConfig, render
from scipy.ndimage import gaussian_filter
src3 = open("out/mk/mc_band3.py").read(); exec(src3[src3.index("def orient_hist"):src3.index("groups = ")])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.RandomState(0)
va = Bank("bank", "mk", shards=[len(Bank("bank", "mk").fields) - 1])
sel = np.sort(rng.choice(len(va.stab["regime"]), 1500, replace=False)); Fv, th = va.get(sel); reg = va.stab["regime"][sel].numpy()
Fv = Fv[reg == 0][:500]
for la in [0.0, 0.3, 0.6, 0.9]:
    cfg = RenderConfig.v3(out_size=128, log10_aspect=(la, la + 1e-6), min_crop=0.03)
    X = render(Fv.to(dev), cfg, generator=torch.Generator(device=dev).manual_seed(3)).cpu()[:, 0].numpy().astype(np.float64)
    H = orient_hist(X - X.mean(1, keepdims=True))[:, 0]
    print(f"mk stable, alpha {10**la:4.1f}: vertical-line frac median {np.median(H):.2f}, >0.7 {np.mean(H > 0.7):.2f}", flush=True)
