"""Summarise ppc.json and draw the mosaic. System python (matplotlib). Run from out/gbif."""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
R = json.load(open("ppc_r2.json"))
names = [f"r{i}a{j}" for i in range(8) for j in range(3)] + ["q10", "q25", "q50", "q75", "q90", "mid", "edge", "low"]
print("kind   n  d_post med  d_pri med  ratio med  frac(post<pri)  d_post_min med  frac_pattern")
for k in ["inf", "non", "sim"]:
    r = [x for x in R if x["kind"] == k and x["d_post"] is not None]
    dp = np.array([x["d_post"] for x in r]); dq = np.array([x["d_pri"] for x in r])
    print(f"{k:4s} {len(r):4d}  {np.median(dp):9.2f}  {np.median(dq):9.2f}  {np.median(dp / dq):8.2f}  {np.mean(dp < dq):12.2f}  "
          f"{np.median([x['d_post_min'] for x in r]):12.2f}  {np.median([x['frac_pattern'] for x in r]):.2f}")
print("\nPP p-values: fraction outside [0.05,0.95] (sims = reference; both ~ calibrated if similar), KS stat vs uniform")
ext = {}
for k in ["inf", "non", "sim"]:
    Pm = np.array([x["pit"] for x in R if x["kind"] == k and x["pit"] is not None])
    ext[k] = ((Pm < 0.05) | (Pm > 0.95)).mean(0)
    print(f"{k}: mean extreme frac {ext[k].mean():.2f}; median KS {np.median([stats.kstest(Pm[:, j], 'uniform').statistic for j in range(Pm.shape[1])]):.2f}")
o = np.argsort(-(ext["inf"] - ext["sim"]))
print("features most mis-predicted for informative shells (extreme frac inf / non / sim, and direction: mean PIT inf):")
Pinf = np.array([x["pit"] for x in R if x["kind"] == "inf" and x["pit"] is not None])
for j in o[:10]: print(f"  {names[j]:5s} {ext['inf'][j]:.2f} / {ext['non'][j]:.2f} / {ext['sim'][j]:.2f}   mean PIT {Pinf[:, j].mean():.2f}")
print("best-predicted:", [names[j] for j in o[-6:]])
# per species (informative only)
sp = {}
for x in R:
    if x["kind"] == "inf" and x["d_post"] is not None: sp.setdefault(x["sp"], []).append(x["d_post"] / x["d_pri"])
print("informative, by species (n>=4): median d_post/d_pri", {k: round(float(np.median(v)), 2) for k, v in sorted(sp.items(), key=lambda t: np.median(t[1])) if len(v) >= 4})
# mosaic
fs = sorted(glob.glob("ppc_r2_img/*.npz"))
inf = [f for f in fs if str(np.load(f)["kind"]) == "inf"][:14]; sims = [f for f in fs if str(np.load(f)["kind"]) == "sim"][:2]
sel = inf + sims
fig, ax = plt.subplots(len(sel), 7, figsize=(10.5, 1.55 * len(sel)))
for r, f in enumerate(sel):
    z = np.load(f); ax[r, 0].imshow(z["real"], cmap="gray", vmin=0, vmax=255)
    ax[r, 0].set_ylabel(("sim: " if str(z["kind"]) == "sim" else "") + str(z["sp"]), rotation=0, ha="right", va="center", fontsize=8)
    for k in range(6):
        if k < len(z["pp"]): ax[r, k + 1].imshow(z["pp"][k], cmap="gray", vmin=0, vmax=255); ax[r, k + 1].set_title(f"{z['d'][k]:.2f}", fontsize=6, pad=1)
    for a in ax[r]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_title("target", fontsize=8)
fig.suptitle("Posterior-predictive draws (OE CNN, AI model): target | 6 random draws (number = summary distance)", fontsize=9)
fig.tight_layout(); fig.savefig("ppc_r2_mosaic.png", dpi=110); print("saved ppc_r2_mosaic.png")
