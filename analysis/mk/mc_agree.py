"""Aspect invariance: per-shell decomposition on the squeezed production crop vs on physically square windows.
argv: ARROW_NPZ SQUARE_NPZ TAG.  System python."""
import sys, json
import numpy as np
from scipy import stats
from scipy.special import logsumexp
A, Sq, tag = np.load(sys.argv[1], allow_pickle=True), np.load(sys.argv[2], allow_pickle=True), sys.argv[3]
names = list(A["names"]); iA = next(i for i, n in enumerate(names) if "~" not in n and n != "mk"); iAT = names.index(names[iA] + "~T")
iM, iMT = names.index("mk"), names.index("mk~T"); swap = np.arange(4); swap[[iA, iAT, iM, iMT]] = [iAT, iA, iMT, iM]
zs = 0.5 * (A["real_z"] + A["real_zT"][:, swap])
P = dict(sym=logsumexp(zs[:, [iM, iMT]], 1) - logsumexp(zs[:, [iA, iAT]], 1),
         delta=(zs[:, iM] - zs[:, iMT]) - (zs[:, iA] - zs[:, iAT]),
         orient=logsumexp(zs[:, [iA, iM]], 1) - logsumexp(zs[:, [iAT, iMT]], 1))
grp = Sq["grp"]
print(f"[{tag}] squeezed crop vs square windows (median per group; Spearman across all 2346 shells)")
for k in ["sym", "delta", "orient"]:
    q = Sq[f"Q_{k}"]; r = stats.spearmanr(P[k], q).statistic
    line = f"  {k:6s} rho {r:+.2f}  median |diff| {np.median(np.abs(P[k] - q)):.2f} |"
    for g in ["tent", "spot", "other"]:
        m = grp == g; line += f" {g} {np.median(P[k][m]):+.2f} vs {np.median(q[m]):+.2f} ({np.mean(P[k][m] > 0):.2f} vs {np.mean(q[m] > 0):.2f}) |"
    print(line)
