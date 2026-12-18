"""Line-orientation coverage of v2 vs v3 renders (fraction of coherent line energy within 15 deg of the time axis)."""
import os, sys
import numpy as np, torch
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk"))
from morpho.bank import Bank
from morpho.render import RenderConfig, render
from scipy.ndimage import gaussian_filter
src3 = open("out/mk/mc_band3.py").read(); exec(src3[src3.index("def orient_hist"):src3.index("groups = ")])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.RandomState(0)
for bm in ["ai_wide", "mk"]:
    va = Bank("bank", bm, shards=[len(Bank("bank", bm).fields) - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 600, replace=False)); Fv, _ = va.get(sel); reg = va.stab["regime"][sel].numpy()
    for nm in ["v2", "v3"]:
        X = render(Fv.to(dev), RenderConfig.named(nm, out_size=128), generator=torch.Generator(device=dev).manual_seed(3)).cpu()[:, 0].numpy().astype(np.float64)
        H = orient_hist(X - X.mean(1, keepdims=True))[:, 0]
        m = reg == 0
        print(f"{bm:8s} {nm}: vertical-line frac median {np.median(H):.2f} [10-90%: {np.percentile(H, 10):.2f}-{np.percentile(H, 90):.2f}]"
              f"  frac of renders > 0.7: {np.mean(H > 0.7):.2f}   stable only median {np.median(H[m]):.2f}, >0.7: {np.mean(H[m] > 0.7):.2f}", flush=True)
print("real tents/spots median 0.81/0.79 (squeezed crops), square windows ~0.1")
