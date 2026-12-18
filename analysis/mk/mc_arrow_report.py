"""Report for the time-arrow classifier {ai, ai~T, mk, mk~T}. System python, run from project root.
argv: ARROW_NPZ   -> prints summary, writes out/mk/mc_arrow.png

Symmetrised log-likelihoods (equal class priors, so differences are log-likelihood ratios):
  zs_c(x) = (z_c(x) + z_cbar(x^T)) / 2
  log B_full  = zs_mk - zs_ai                                  (each model must also explain the orientation)
  log B_sym   = LSE(zs_mk, zs_mkT) - LSE(zs_ai, zs_aiT)        (orientation marginalised: texture evidence)
  A_M         = zs_M - zs_MT = log p(x|M) / p(x^T|M)            (does x look correctly oriented under M?)
  Delta       = A_mk - A_ai = log B(x) - log B(x^T)            (time-arrow-specific Bayes factor)"""
import json, sys
import numpy as np
from scipy import stats
from scipy.special import logsumexp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = np.load(sys.argv[1], allow_pickle=True)
names = list(D["names"]); iA = next(i for i, n in enumerate(names) if "~" not in n and n != "mk"); iAT = names.index(names[iA] + "~T")
iM, iMT = names.index("mk"), names.index("mk~T")
swap = np.arange(len(names)); swap[[iA, iAT, iM, iMT]] = [iAT, iA, iMT, iM]
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus",
        "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
cA, cM, cN = "#257de0", "#f47230", "#8a8a8a"


def decomp(z, zT):
    zs = 0.5 * (z + zT[:, swap])
    return dict(full=zs[:, iM] - zs[:, iA],
                sym=logsumexp(zs[:, [iM, iMT]], 1) - logsumexp(zs[:, [iA, iAT]], 1),
                Amk=zs[:, iM] - zs[:, iMT], Aai=zs[:, iA] - zs[:, iAT],
                delta=(zs[:, iM] - zs[:, iMT]) - (zs[:, iA] - zs[:, iAT]),
                orient=logsumexp(zs[:, [iA, iM]], 1) - logsumexp(zs[:, [iAT, iMT]], 1),
                cons=np.abs(z - zT[:, swap]).mean(1))


print(f"run step {int(D['step'])}  classes {names}")
# ---------- sims
z, zT, bank = D["sim_z"], D["sim_zT"], D["sim_bank"]
y = np.array([iM if b == "mk" else iA for b in bank])
Z = np.concatenate([z, zT]); Y = np.concatenate([y, swap[y]])
P = np.exp(Z); acc = (P.argmax(1) == Y).mean()
conf = np.zeros((4, 4))
for t in range(4):
    for p_ in range(4): conf[t, p_] = np.mean(P[Y == t].argmax(1) == p_) if (Y == t).any() else np.nan
ce = -np.mean(Z[np.arange(len(Y)), Y])
print(f"held-out sims (both orientations): n {len(Y)}  4-class acc {acc:.3f}  CE {ce:.3f} (ln4 = 1.386)")
print("  confusion (rows true, cols predicted)", [names[i] for i in range(4)]); print(np.round(conf, 3))
S = decomp(z, zT)
for b in dict.fromkeys(bank):
    s = bank == b
    print(f"  true {b:8s}: median log B_full {np.median(S['full'][s]):+.2f}  log B_sym {np.median(S['sym'][s]):+.2f}  "
          f"Delta {np.median(S['delta'][s]):+.2f} (frac>0 {np.mean(S['delta'][s] > 0):.2f})  orientation logit {np.median(S['orient'][s]):+.2f}"
          f"  symmetry gap {np.median(S['cons'][s]):.3f}")
reg = D["sim_regime"]
for r, rn in [(0, "stable"), (2, "Hopf")]:
    s = (bank == "mk") & (reg == r)
    if s.sum() > 20: print(f"  mk {rn:6s}: Delta median {np.median(S['delta'][s]):+.2f}  log B_sym {np.median(S['sym'][s]):+.2f}")

# ---------- real
R = decomp(D["real_z"], D["real_zT"]); Ph = decomp(D["phase_z"], D["phase_zT"])
summ = {(str(s["occ"]), int(s["j"])): s["sp"] for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
sp = np.array([summ[(str(o), int(j))] for o, j in zip(D["occ"], D["j"])])
grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
zr, zR = D["real_z"], D["real_zR"]
print(f"\nreal shells n {len(sp)}  symmetry gap |z(x) - z_swap(x^T)| median {np.median(R['cons']):.3f}"
      f"  time-reversal shift |z(x) - z(x_R)| median {np.median(np.abs(zr - zR).mean(1)):.3f}")
print(f"  P(correct axis) = sigmoid(orientation logit): median {np.median(1 / (1 + np.exp(-R['orient']))):.3f}"
      f"  frac > 0.5 {np.mean(R['orient'] > 0):.3f}   phase null median {np.median(1 / (1 + np.exp(-Ph['orient']))):.3f}")
for k, lab in [("full", "log B_full"), ("sym", "log B_sym (texture)"), ("delta", "Delta (time arrow)"), ("Amk", "A_mk"), ("Aai", "A_ai")]:
    print(f"  {lab:20s} all: median {np.median(R[k]):+.2f}  >2 {np.mean(R[k] > 2):.3f}  <-2 {np.mean(R[k] < -2):.3f}   phase median {np.median(Ph[k]):+.2f} |>2| {np.mean(np.abs(Ph[k]) > 2):.3f}")
for g in ["tent", "spot", "other"]:
    s = grp == g
    print(f"  {g:5s} n {s.sum():4d}  full {np.median(R['full'][s]):+.2f}  sym {np.median(R['sym'][s]):+.2f} (>0 {np.mean(R['sym'][s] > 0):.2f})"
          f"  Delta {np.median(R['delta'][s]):+.2f} (>0 {np.mean(R['delta'][s] > 0):.2f}, Wilcoxon p {stats.wilcoxon(R['delta'][s]).pvalue:.1g})"
          f"  A_mk {np.median(R['Amk'][s]):+.2f}  A_ai {np.median(R['Aai'][s]):+.2f}")
print(f"  tent vs spot: sym MW p {stats.mannwhitneyu(R['sym'][grp == 'tent'], R['sym'][grp == 'spot']).pvalue:.1g}"
      f"   Delta MW p {stats.mannwhitneyu(R['delta'][grp == 'tent'], R['delta'][grp == 'spot']).pvalue:.1g}")
print("  species (n>=10): n, median sym, median Delta, frac Delta>0, sign-test p")
tab = []
for s0 in sorted(set(sp)):
    v = R["delta"][sp == s0]
    if len(v) >= 10:
        k = int((v > 0).sum()); tab.append((s0, len(v), np.median(R["sym"][sp == s0]), np.median(v), k / len(v), stats.binomtest(k, len(v)).pvalue))
tab.sort(key=lambda t: -t[3])
for t in tab[:10] + [("...",)] + tab[-6:]:
    print("   " + ("..." if len(t) == 1 else f"{t[0]:16s} {t[1]:3d} {t[2]:+.2f} {t[3]:+.2f} {t[4]:.2f} p={t[5]:.1g}{' *tent' if t[0] in TENT else ' *spot' if t[0] in SPOT else ''}"))
for g in ["tent", "spot"]:
    sel = [t for t in tab if (t[0] in TENT if g == "tent" else t[0] in SPOT)]
    print(f"  {g} species with Delta sign-test p<0.05: " + ", ".join(f"{t[0]} {t[3]:+.2f}" for t in sel if t[5] < 0.05))

# ---------- figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
a = ax[0]; im = a.imshow(conf, cmap="Greys", vmin=0, vmax=1)
lbl = [n.replace("_wide", "").replace("~T", "ᵀ").replace("ai", "AI") for n in names]
a.set_xticks(range(4)); a.set_xticklabels(lbl); a.set_yticks(range(4)); a.set_yticklabels(lbl)
for t in range(4):
    for p_ in range(4): a.text(p_, t, f"{conf[t, p_]:.2f}", ha="center", va="center", color="white" if conf[t, p_] > .5 else "black", fontsize=9)
a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(f"Held-out sims, both orientations (acc {acc:.2f})", fontsize=10)
a = ax[1]
for g, col in [("other", cN), ("spot", cA), ("tent", cM)]:
    s = grp == g; a.scatter(R["sym"][s], R["delta"][s], s=6 if g == "other" else 12, color=col, alpha=.45 if g == "other" else .8, edgecolors="none", label=f"{g} ({s.sum()})")
a.axhline(0, color=cN, lw=.8); a.axvline(0, color=cN, lw=.8)
a.set_xlabel("log B_sym  (orientation-free, mk : AI)"); a.set_ylabel("Δ = log B(x) − log B(xᵀ)  (time arrow)")
a.set_title("2,346 real shells", fontsize=10); a.legend(frameon=False, fontsize=8, markerscale=2)
a = ax[2]; sel = sorted([t for t in tab if t[0] in TENT | SPOT or t[1] >= 25], key=lambda t: t[3])
for i, t in enumerate(sel):
    v = R["delta"][sp == t[0]]; q1, q3 = np.percentile(v, [25, 75]); col = cM if t[0] in TENT else cA if t[0] in SPOT else cN
    a.plot([q1, q3], [i, i], color=col, lw=2); a.plot(t[3], i, "o", color=col, ms=4)
a.set_yticks(range(len(sel))); a.set_yticklabels([f"{t[0]} ({t[1]})" for t in sel], fontsize=6.5); a.axvline(0, color=cN, ls="--", lw=1)
a.set_xlabel("Δ (time-arrow log B): median, IQR"); a.set_title("Species (orange tent, blue spot/dash, grey n≥25)", fontsize=10)
fig.tight_layout(); fig.savefig("out/mk/mc_arrow.png", dpi=130); print("saved out/mk/mc_arrow.png")
