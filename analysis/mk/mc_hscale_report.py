"""Does the mk preference of mc_v1 come from photo scale? System python, run from project root.
argv: HSCALE_JSON MC_V1_JSON MC_HM_JSON   -> prints summary, writes out/mk/mc_hscale.png
HSCALE: classifier mk@[-0.7,0) vs mk@[0,0.5): P(hi | x) = probability the image looks like a photo scale
(log10 h >= 0) that only the mk prior covers."""
import json, sys
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

H, V1, HM = (json.load(open(f)) for f in sys.argv[1:4])
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus",
        "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
cA, cM, cN = "#257de0", "#f47230", "#8a8a8a"

# ---------- sims
S = H["sim"]; m = np.array([s["m"] for s in S]); p = np.array([s["p"] for s in S]); lh = np.array([s["lh"] for s in S])
mk = m == "mk"; y = lh[mk] >= 0
auc = stats.mannwhitneyu(p[mk][y], p[mk][~y]).statistic / (y.sum() * (~y).sum())
print(f"scale detector {H['run']} step {H['step']}: mk held-out n {mk.sum()}  acc {np.mean((p[mk] > .5) == y):.3f}  AUC {auc:.3f}")
bins = np.arange(-0.7, 0.51, 0.1); bi = np.clip(np.digitize(lh, bins) - 1, 0, len(bins) - 2)
curve = [(bins[k] + 0.05, np.median(p[mk & (bi == k)]), *np.quantile(p[mk & (bi == k)], [.25, .75])) for k in range(len(bins) - 1) if (mk & (bi == k)).sum() >= 20]
print("  mk sims: median P(hi) by log10 h bin:", [(round(a, 2), round(b, 3)) for a, b, _, _ in curve])
if (m == "ai").any():
    pa = p[m == "ai"]; print(f"  AI sims (all log10 h < 0): median P(hi) {np.median(pa):.3f}  frac >0.5 {np.mean(pa > .5):.3f}  >0.9 {np.mean(pa > .9):.3f}")

# ---------- real
key = lambda r: (r["occ"], r["j"])
d1 = {key(r): r for r in V1["real"]}; dh = {key(r): r for r in HM["real"]}
R = H["real"]; ks = [key(r) for r in R]
summ = {(s["occ"], s["j"]): s for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
sp = np.array([summ[k]["sp"] for k in ks]); grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
Ph = np.array([r["real"] for r in R]); P1 = np.array([d1[k]["real"] for k in ks]); Pm = np.array([dh[k]["real"] for k in ks])
print("\nreal shells n", len(R))
for c in ["real", "transpose", "phase"]:
    v = np.array([r[c] for r in R]); print(f"  {c:9s} P(hi): median {np.median(v):.3f}  >0.5 {np.mean(v > .5):.3f}  >0.9 {np.mean(v > .9):.3f}  <0.1 {np.mean(v < .1):.3f}")
for g in ["tent", "spot", "other"]:
    s = grp == g; print(f"  {g:5s} n {s.sum():4d}  P(hi) median {np.median(Ph[s]):.3f}  frac>0.5 {np.mean(Ph[s] > .5):.3f}   P_v1(mk) {np.median(P1[s]):.3f}  P_hm(mk) {np.median(Pm[s]):.3f}")
D = logit(P1) - logit(Pm)
print(f"  Spearman(logit P(hi), logit P_v1(mk)) = {stats.spearmanr(logit(Ph), logit(P1))[0]:.3f}")
print(f"  Spearman(logit P(hi), logit P_v1 - logit P_hm) = {stats.spearmanr(logit(Ph), D)[0]:.3f}")
for lo_, hi_, nm in [(0, .2, "P(hi)<0.2"), (.2, .8, "0.2-0.8"), (.8, 1.01, "P(hi)>0.8")]:
    s = (Ph >= lo_) & (Ph < hi_)
    print(f"  {nm:9s} n {s.sum():4d}  P_v1(mk)>0.9 {np.mean(P1[s] > .9):.3f}  P_hm(mk)>0.9 {np.mean(Pm[s] > .9):.3f}  median log-BF shift v1-hm {np.median(D[s]):+.2f}")
tab = sorted([(s, (sp == s).sum(), np.median(Ph[sp == s])) for s in set(sp) if (sp == s).sum() >= 5], key=lambda t: -t[2])
print("  most large-scale-like species:", [(s, int(n), round(float(a), 2)) for s, n, a in tab[:12]])
print("  most small-scale-like species:", [(s, int(n), round(float(a), 2)) for s, n, a in tab[-8:]])

# ---------- figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
a = ax[0]; x, med, q1, q3 = map(np.array, zip(*curve))
a.fill_between(x, q1, q3, color=cM, alpha=.2, lw=0); a.plot(x, med, "-o", color=cM, label="mk sims: median, IQR")
if (m == "ai").any():
    a.axhline(np.median(p[m == "ai"]), color=cA, ls="--", label="AI sims (all log10 h < 0): median")
a.axvline(0, color=cN, lw=1); a.text(0.02, 0.5, "AI prior ends", color=cN, fontsize=8, rotation=90, va="center")
a.set_xlabel("true log10 h"); a.set_ylabel("P(large scale | image)"); a.set_title("Scale detector on held-out sims", fontsize=10); a.legend(frameon=False, fontsize=8)
a = ax[1]; e = np.linspace(0, 1, 21)
for c, col in [("phase", cN), ("transpose", cA), ("real", cM)]:
    a.hist([r[c] for r in R], bins=e, histtype="step", lw=2, color=col, label={"phase": "phase-randomised", "transpose": "transposed", "real": "real"}[c])
a.set_xlabel("P(large scale | shell)"); a.set_ylabel("shells"); a.set_title("2,346 real shells", fontsize=10); a.legend(frameon=False, fontsize=8)
a = ax[2]; sc = a.scatter(logit(Pm), logit(P1), c=Ph, cmap="Oranges", vmin=0, vmax=1, s=7, edgecolors="none")
lim = [-5, 9.5]; a.plot(lim, lim, color=cN, lw=1); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("log B(mk:AI), scale-matched (mc_hm_v1)"); a.set_ylabel("log B(mk:AI), full priors (mc_v1)")
a.set_title("Per shell; colour = P(large scale)", fontsize=10); fig.colorbar(sc, ax=a, fraction=.046)
fig.tight_layout(); fig.savefig("out/mk/mc_hscale.png", dpi=130); print("saved out/mk/mc_hscale.png")
