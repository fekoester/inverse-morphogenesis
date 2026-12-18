"""Report for the AI-vs-mk model-choice classifier. System python. Run from project root.
argv: MC_JSON [TAG]   -> prints the summary, writes out/mk/mc_<TAG>.png"""
import json, sys
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

MC = json.load(open(sys.argv[1])); TAG = sys.argv[2] if len(sys.argv) > 2 else "mc"
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus",
        "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
REG = ["stable", "Turing", "Hopf", "other"]
print(f"run {MC['run']}  h_match {MC['h_match']}  step {MC['step']}")

# ---------- sims
S = MC["sim"]; p = np.array([s["p"] for s in S]); y = np.array([s["m"] == "mk" for s in S]); reg = np.array([s["regime"] for s in S]); lh = np.array([s["lh"] for s in S])
auc = stats.mannwhitneyu(p[y], p[~y]).statistic / (y.sum() * (~y).sum())
ce = -np.mean(np.where(y, np.log(np.clip(p, 1e-12, 1)), np.log(np.clip(1 - p, 1e-12, 1))))
print(f"\nheld-out sims: n {len(p)}  acc {np.mean((p > 0.5) == y):.3f}  AUC {auc:.3f}  CE {ce:.3f} nats (prior-odds baseline 0.693)")
edges = np.linspace(0, 1, 11); b = np.clip(np.digitize(p, edges) - 1, 0, 9)
rel = [(p[b == k].mean(), y[b == k].mean(), (b == k).sum()) for k in range(10) if (b == k).sum() >= 20]
print("reliability (mean predicted P(mk) -> empirical frac mk, n):", [(round(a, 2), round(c, 2), n) for a, c, n in rel])
print("ECE", round(sum(n * abs(a - c) for a, c, n in rel) / sum(n for _, _, n in rel), 3))
for m in MC["models"]:
    for r in range(4):
        s = np.array([x["m"] == m and x["regime"] == r for x in S])
        if s.sum() >= 20: print(f"  true {m:2s} {REG[r]:7s} n {s.sum():5d}  median P(mk) {np.median(p[s]):.3f}  correct {np.mean((p[s] > 0.5) == (m == 'mk')):.3f}")
for m in MC["models"]:
    s = np.array([x["m"] == m for x in S]); q = np.quantile(lh[s], [0, .25, .5, .75, 1])
    bb = np.clip(np.digitize(lh[s], q[1:-1]), 0, 3)
    print(f"  true {m}: median P(mk) by log10 h quartile", [round(float(np.median(p[s][bb == k])), 3) for k in range(4)], "edges", q.round(2).tolist())
if "integ" in MC:
    I = MC["integ"]; po, pn = np.array(I["p_old"]), np.array(I["p_new"])
    print(f"\nintegrator control (AI held-out theta, old bank integrator vs current IMEX re-simulation): accepted {I['accepted_new']}/{I['n']}")
    print(f"  median P(mk) old {np.median(po):.3f}  new {np.median(pn):.3f}   frac >0.5 old {np.mean(po > .5):.3f} new {np.mean(pn > .5):.3f}   KS p {stats.ks_2samp(po, pn).pvalue:.2g}")

# ---------- real
R = MC["real"]
print("\nreal shells (n=%d):" % len(R))
for c in ["real", "transpose", "phase"]:
    v = np.array([r[c] for r in R]); print(f"  {c:9s} median P(mk) {np.median(v):.3f}  mean {v.mean():.3f}  >0.9 {np.mean(v > .9):.3f}  <0.1 {np.mean(v < .1):.3f}  |logit|>2 {np.mean(np.abs(logit(v)) > 2):.3f}")
summ = {(s["occ"], s["j"]): s for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
summA = {(s["occ"], s["j"]): s for s in json.load(open("out/gbif/all3_summary_r2.json"))["per_shell"]}
key = lambda r: (r["occ"], r["j"])
sp = np.array([summ[key(r)]["sp"] for r in R]); P = np.array([r["real"] for r in R]); L = logit(P)
igm = np.array([summ[key(r)]["ig"] for r in R]); iga = np.array([summA[key(r)]["ig"] for r in R])
pst = np.array([summ[key(r)]["p"][0] for r in R])
print(f"  P(mk) by NPE informativeness: IG_mk>1 & IG_AI<=1 {np.median(P[(igm > 1) & (iga <= 1)]):.3f} (n {((igm > 1) & (iga <= 1)).sum()}),"
      f" IG_AI>1 & IG_mk<=1 {np.median(P[(iga > 1) & (igm <= 1)]):.3f} (n {((iga > 1) & (igm <= 1)).sum()}),"
      f" both {np.median(P[(igm > 1) & (iga > 1)]):.3f}, neither {np.median(P[(igm <= 1) & (iga <= 1)]):.3f}")
print(f"  Spearman(logit P(mk), mk-posterior P(stable rest)) = {stats.spearmanr(L, pst)[0]:.3f}")
grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
for gname in ["tent", "spot", "other"]:
    v = P[grp == gname]; print(f"  {gname:5s} n {len(v):4d}  median P(mk) {np.median(v):.3f}  frac>0.5 {np.mean(v > .5):.3f}")
print(f"  tent vs spot Mann-Whitney p = {stats.mannwhitneyu(P[grp == 'tent'], P[grp == 'spot']).pvalue:.2g}")
# species
sps = [s for s in set(sp) if s != "NA" and (sp == s).sum() >= 5]
for c in ["real", "phase", "transpose"]:
    v = logit(np.array([r[c] for r in R])); m = np.isin(sp, sps)
    print(f"  species ANOVA on logit P(mk) [{c}]: F {stats.f_oneway(*[v[sp == s] for s in sps]).statistic:.2f}  p {stats.f_oneway(*[v[sp == s] for s in sps]).pvalue:.1e}  ({len(sps)} species)")
tab = sorted([(s, (sp == s).sum(), np.median(P[sp == s]), np.mean(P[sp == s] > .5)) for s in sps], key=lambda t: -t[2])
print("  most mk-like species:", [(s, n, round(float(a), 2)) for s, n, a, _ in tab[:15]])
print("  most AI-like species:", [(s, n, round(float(a), 2)) for s, n, a, _ in tab[-12:]])

# ---------- concordance with the paired PPC (identical target reconstruction as ppc_mk.py / ppc_v2.py)
rs = np.random.RandomState(0); summ_r2 = json.load(open("out/gbif/all3_summary_r2.json"))["per_shell"]
inf = [s for s in summ_r2 if s["ig"] > 1.0]; non = [s for s in summ_r2 if s["ig"] < 0.19]
inf = [inf[i] for i in rs.permutation(len(inf))[:251]]; non = [non[i] for i in rs.permutation(len(non))[:251]]
tg = inf + non; A = json.load(open("out/gbif/ppc_r2.json")); M = json.load(open("out/gbif/ppc_mk.json"))
pm = {key(r): r["real"] for r in R}
ok = [i for i in range(len(tg)) if A[i]["d_post"] is not None and M[i]["d_post"] is not None and A[i]["sp"] == tg[i]["sp"]]
lr = np.array([np.log(M[i]["d_post"] / A[i]["d_post"]) for i in ok]); lm = logit(np.array([pm[(tg[i]["occ"], tg[i]["j"])] for i in ok]))
print(f"\nconcordance with paired PPC ({len(ok)} shells): Spearman(logit P(mk), log d_mk/d_AI) = {stats.spearmanr(lm, lr)[0]:.3f}  p {stats.spearmanr(lm, lr)[1]:.1e}")
hi_ = lm > logit(0.8); lo_ = lm < logit(0.2)
print(f"  median log(d_mk/d_AI): P(mk)>0.8 {np.median(lr[hi_]):+.3f} (n {hi_.sum()})   P(mk)<0.2 {np.median(lr[lo_]):+.3f} (n {lo_.sum()})   rest {np.median(lr[~hi_ & ~lo_]):+.3f}")

# ---------- figure
cA, cM, cN = "#257de0", "#f47230", "#8a8a8a"
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
a = ax[0]; a.plot([0, 1], [0, 1], color=cN, lw=1, ls="--")
a.plot([r[0] for r in rel], [r[1] for r in rel], "o-", color=cM, lw=2, ms=6)
a.set_xlabel("predicted P(mk)"); a.set_ylabel("fraction that are mk"); a.set_title(f"Held-out sims: reliability (AUC {auc:.2f})", fontsize=10)
a = ax[1]; bins = np.linspace(0, 1, 26)
for c, col, lab in [("phase", cN, "phase-randomised"), ("transpose", cA, "transposed"), ("real", cM, "real")]:
    a.hist([r[c] for r in R], bins, histtype="step", lw=2, color=col, label=lab)
a.set_xlabel("P(mk | shell)"); a.set_ylabel("shells"); a.legend(frameon=False, fontsize=8); a.set_title("2,346 real shells and controls", fontsize=10)
a = ax[2]; sel = sorted([t for t in tab if t[0] in TENT | SPOT or t[1] >= 15], key=lambda t: t[2])
yy = np.arange(len(sel))
for k, (s, n, med, _) in enumerate(sel):
    v = P[sp == s]; col = cM if s in TENT else cA if s in SPOT else cN
    a.plot(np.quantile(v, [.25, .75]), [k, k], color=col, lw=2); a.plot(med, k, "o", color=col, ms=5)
a.set_yticks(yy); a.set_yticklabels([f"{s} ({n})" for s, n, _, _ in sel], fontsize=6); a.axvline(0.5, color=cN, lw=1, ls="--")
a.set_xlabel("P(mk): median, IQR"); a.set_title("Species (orange = tent, blue = spot/dash)", fontsize=10)
for a in ax:
    for sd in ("top", "right"): a.spines[sd].set_visible(False)
fig.tight_layout(); fig.savefig(f"out/mk/{TAG}.png", dpi=130); print("saved", f"out/mk/{TAG}.png")
