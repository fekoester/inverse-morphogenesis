"""Merge the two shards of ctrl_infer output on all3 and summarise: null threshold from phase-randomised crops,
informative fraction, per-species tables, species ANOVA. System python. Run from out/gbif."""
import json, os, numpy as np
TAG = os.environ.get("TAG", "ai_oe"); OUTS = os.environ.get("OUTS", "all3_summary.json")
ref = json.load(open(os.environ.get("REF", "../real/ai_oe_ctrl_full.json")))
psd = np.array([r["true"] for r in ref["sim"]]).std(0)
hopf_prior = np.array([r["true_max_re"] for r in ref["sim"] if r["true_regime"] == 2])
shells, cond = [], {}
for k in range(2):
    sh = json.load(open(f"all3_shells_s{k}.json")); o = json.load(open(f"{TAG}_all3_s{k}.json"))
    shells += sh
    for c, rec in o["cond"].items(): cond.setdefault(c, []).extend(rec)
sp = np.array([r[7] for r in shells]); n = len(shells)
ig = {c: np.array([np.sum(np.log(psd / np.array(r["std"]))) for r in rec]) for c, rec in cond.items()}
thr = np.percentile(ig["phase"], 99.5)
print(f"n={n}  null (phase-randomised) IG: median {np.median(ig['phase']):.3f}, 99.5pct {thr:.3f}, max {ig['phase'].max():.3f}")
for c in cond:
    print(f"{c:9s} IG median {np.median(ig[c]):.2f}  frac>thr {np.mean(ig[c] > thr):.3f}  frac>1 {np.mean(ig[c] > 1):.3f}  "
          f"meanP(Hopf) {np.mean([r['regime'][2] for r in cond[c]]):.2f}")
inf = ig["real"] > 1.0
R = cond["real"]
mr = np.array([r["max_re_med"] for r in R]); ph = np.array([r["regime"] for r in R]); M = np.array([r["mean"] for r in R])
print(f"informative (IG>1): {inf.sum()} shells; P(Hopf) med {np.median(ph[inf, 2]):.2f}; regime mean {ph[inf].mean(0).round(2)}; "
      f"max_re med {np.median(mr[inf]):.3f} = pct {np.mean(hopf_prior < np.median(mr[inf])):.2f} of prior Hopf")
print(f"non-informative: max_re med {np.median(mr[~inf]):.3f}")
# real vs transpose
T = np.array([r["mean"] for r in cond["transpose"]]); D = M - T
print("real-transpose paired |t|:", (np.abs(D.mean(0)) / (D.std(0) / np.sqrt(n))).round(1))
# per species
rows = []
for s in np.unique(sp):
    m = sp == s
    if m.sum() < 5 or s == "NA": continue
    rows.append((s, int(m.sum()), float(np.mean(inf[m])), float(np.median(ig["real"][m])), float(np.median(mr[m])), float(ph[m, 2].mean()), M[m].mean(0)))
rows.sort(key=lambda t: -t[2])
print(f"\nspecies with n>=5: {len(rows)}; species with >=50% informative: {sum(r[2] >= .5 for r in rows)}; with 0%: {sum(r[2] == 0 for r in rows)}")
print("top 25 by informative fraction (species, n, frac IG>1, median IG, median max_re, mean P(Hopf), mean log d, log rho):")
for r in rows[:25]: print(f"  {r[0]:22s} {r[1]:3d} {r[2]:.2f} {r[3]:5.2f} {r[4]:.3f} {r[5]:.2f} {r[6][0]:+.2f} {r[6][1]:+.2f}")
print("bottom 10:")
for r in rows[-10:]: print(f"  {r[0]:22s} {r[1]:3d} {r[2]:.2f} {r[3]:5.2f} {r[4]:.3f} {r[5]:.2f}")
# ANOVA across species n>=5 (permutation)
keep = np.isin(sp, [r[0] for r in rows]); lab = sp[keep]
def F(y, l):
    g = [y[l == x] for x in np.unique(l)]; gm = y.mean(); k = len(g); N = len(y)
    return (sum(len(x) * (x.mean() - gm) ** 2 for x in g) / (k - 1)) / (sum(((x - x.mean()) ** 2).sum() for x in g) / (N - k))
rng = np.random.RandomState(0)
for c in ["real", "transpose", "phase"]:
    Mc = np.array([r["mean"] for r in cond[c]])[keep]; out = []
    Y = list(Mc.T) + [ig[c][keep], np.array([r["max_re_med"] for r in cond[c]])[keep]]
    for y in Y:
        f = F(y, lab); nul = [F(y, rng.permutation(lab)) for _ in range(300)]; out.append(f"{f:.2f}(p={np.mean(np.array(nul) >= f):.3f})")
    print(f"species F [{c}] logd logrho logka logkb logks IG maxre:", " ".join(out))
json.dump(dict(n=n, thr=float(thr), species=[dict(sp=r[0], n=r[1], frac_inf=r[2], ig=r[3], max_re=r[4], p_hopf=r[5], mean=r[6].round(3).tolist()) for r in rows],
               per_shell=[dict(occ=int(shells[i][0]), j=int(shells[i][1]), sp=str(sp[i]), ig=round(float(ig["real"][i]), 3), ig_T=round(float(ig["transpose"][i]), 3),
                               max_re=float(mr[i]), p=ph[i].round(3).tolist(), mean=M[i].round(3).tolist()) for i in range(n)]),
          open(OUTS, "w"))
print("saved", OUTS)
