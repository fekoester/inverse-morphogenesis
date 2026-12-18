"""Paired PPC comparison, AI (ppc_r2.json) vs mk (ppc_mk.json), same targets (identical selection, same index).
System python. Run from out/gbif."""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
A = json.load(open("ppc_r2.json")); M = json.load(open("ppc_mk.json"))
assert len(A) == len(M)
names = [f"r{i}a{j}" for i in range(8) for j in range(3)] + ["q10", "q25", "q50", "q75", "q90", "mid", "edge", "low"]
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus",
        "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
ok = [i for i in range(len(A)) if A[i]["kind"] != "sim" and A[i]["d_post"] is not None and M[i]["d_post"] is not None]
assert all(A[i]["sp"] == M[i]["sp"] and A[i]["kind"] == M[i]["kind"] for i in ok)
print("model  kind  n   d_post med  d_pri med  ratio med  frac(post<pri)  d_post_min med  frac_pattern")
for nm, R in [("AI", A), ("mk", M)]:
    for k in ["inf", "non", "sim"]:
        r = [x for x in R if x["kind"] == k and x["d_post"] is not None]
        dp = np.array([x["d_post"] for x in r]); dq = np.array([x["d_pri"] for x in r])
        print(f"{nm:3s}   {k:4s} {len(r):4d}  {np.median(dp):9.2f}  {np.median(dq):9.2f}  {np.median(dp / dq):8.2f}  {np.mean(dp < dq):12.2f}  "
              f"{np.median([x['d_post_min'] for x in r]):12.2f}  {np.median([x['frac_pattern'] for x in r]):.2f}")
print("\nPaired on identical real targets: log(d_post mk / d_post AI)  (negative = mk closer)")
def paired(sel, label):
    if len(sel) < 3: return
    a = np.array([A[i]["d_post"] for i in sel]); m = np.array([M[i]["d_post"] for i in sel])
    am = np.array([A[i]["d_post_min"] for i in sel]); mm = np.array([M[i]["d_post_min"] for i in sel])
    l = np.log(m / a); w = stats.wilcoxon(l).pvalue
    print(f"  {label:22s} n={len(sel):3d}  median log ratio {np.median(l):+.3f}  (x{np.exp(np.median(l)):.2f})  mk better {np.mean(l < 0):.2f}  "
          f"Wilcoxon p={w:.1e}  | best-draw: median log {np.median(np.log(mm / am)):+.3f}")
for k in ["inf", "non"]: paired([i for i in ok if A[i]["kind"] == k], k)
paired([i for i in ok if A[i]["sp"] in TENT], "tent species")
paired([i for i in ok if A[i]["sp"] in SPOT], "spot/dash species")
paired([i for i in ok if A[i]["sp"] not in TENT | SPOT], "other")
print("\nExtreme-PIT fraction (outside [0.05,0.95]), mean over 32 features:")
for nm, R in [("AI", A), ("mk", M)]:
    s = []
    for k in ["inf", "non", "sim"]:
        P = np.array([x["pit"] for x in R if x["kind"] == k and x["pit"] is not None]); s.append(f"{k} {((P < 0.05) | (P > 0.95)).mean():.3f}")
    Pt = np.array([R[i]["pit"] for i in ok if R[i]["sp"] in TENT]); s.append(f"tent {((Pt < 0.05) | (Pt > 0.95)).mean():.3f}")
    print(f"  {nm}: " + "  ".join(s))
Pa = np.array([A[i]["pit"] for i in ok if A[i]["kind"] == "inf"]); Pm = np.array([M[i]["pit"] for i in ok if A[i]["kind"] == "inf"])
ea, em = ((Pa < .05) | (Pa > .95)).mean(0), ((Pm < .05) | (Pm > .95)).mean(0)
o = np.argsort(-(ea - em))
print("features where mk fixes most (inf extreme frac AI -> mk; mean PIT AI -> mk):")
for j in o[:8]: print(f"  {names[j]:5s} {ea[j]:.2f} -> {em[j]:.2f}   {Pa[:, j].mean():.2f} -> {Pm[:, j].mean():.2f}")
print("features worst for mk:")
for j in np.argsort(-em)[:6]: print(f"  {names[j]:5s} {ea[j]:.2f} -> {em[j]:.2f}   {Pa[:, j].mean():.2f} -> {Pm[:, j].mean():.2f}")
sp = {}
for i in ok:
    if A[i]["kind"] == "inf": sp.setdefault(A[i]["sp"], []).append(np.log(M[i]["d_post"] / A[i]["d_post"]))
print("by species (inf, n>=4): median log(d_mk/d_AI)", {k: round(float(np.median(v)), 2) for k, v in sorted(sp.items(), key=lambda t: np.median(t[1])) if len(v) >= 4})

# mosaic: same targets, AI draws vs mk draws; prefer tent and spot species
fa = sorted(glob.glob("ppc_r2_img/*.npz")); fm = sorted(glob.glob("ppc_mk_img/*.npz"))
pairs = []
for f in fm:
    g = "ppc_r2_img/" + os.path.basename(f)
    if not os.path.exists(g): continue
    za, zm = np.load(g), np.load(f)
    if str(zm["kind"]) == "sim" or za["real"].shape != zm["real"].shape or not np.array_equal(za["real"], zm["real"]): continue
    pairs.append((str(zm["sp"]), g, f))
pri = lambda s: 0 if s in TENT else (1 if s in SPOT else 2)
pairs.sort(key=lambda t: pri(t[0])); sel = pairs[:14]
print("mosaic rows:", [s for s, _, _ in sel], f"(of {len(pairs)} matched)")
fig, ax = plt.subplots(len(sel), 7, figsize=(10.5, 1.55 * len(sel)))
for r, (s, g, f) in enumerate(sel):
    za, zm = np.load(g), np.load(f)
    ax[r, 0].imshow(zm["real"], cmap="gray", vmin=0, vmax=255)
    ax[r, 0].set_ylabel(s, rotation=0, ha="right", va="center", fontsize=8)
    for k in range(3):
        for c, z in [(1 + k, za), (4 + k, zm)]:
            if k < len(z["pp"]): ax[r, c].imshow(z["pp"][k], cmap="gray", vmin=0, vmax=255); ax[r, c].set_title(f"{z['d'][k]:.2f}", fontsize=6, pad=1)
    for a in ax[r]: a.set_xticks([]); a.set_yticks([])
fig.suptitle("Posterior-predictive draws on identical targets (number = summary distance to target)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.975))
for c, t in [(0, "target"), (2, "AI: 3 draws"), (5, "mk: 3 draws")]:
    b = ax[0, c].get_position(); fig.text((b.x0 + b.x1) / 2, b.y1 + 0.009, t, ha="center", fontsize=8, weight="bold")
fig.savefig("ppc_mk_vs_ai_mosaic.png", dpi=110); print("saved ppc_mk_vs_ai_mosaic.png")
