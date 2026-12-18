"""Second-level calibration: P(mk | orient, sym, Delta) for each real shell from its k nearest sims; plus an OOD distance."""
import sys, numpy as np
src = open("out/mk/mc_arrow_report.py").read(); exec(src[:src.index("tab = ")] if "tab = " in src else src.split("print(\"  species")[0])
S = decomp(D["sim_z"], D["sim_zT"]); bank = D["sim_bank"]; R = decomp(D["real_z"], D["real_zT"])
keys = ["orient", "sym", "delta"]
Fs = np.stack([S[k] for k in keys], 1); Fr = np.stack([R[k] for k in keys], 1); sd = Fs.std(0); Fs, Fr = Fs / sd, Fr / sd
ismk = (bank == "mk").astype(float); k = 50
def knn(Q, excl=False):
    d = np.sqrt(((Q[:, None] - Fs[None]) ** 2).sum(-1))
    if excl: d[np.arange(len(Q)), np.arange(len(Q))] = np.inf
    o = np.argsort(d, 1)[:, :k]; return ismk[o].mean(1), np.take_along_axis(d, o[:, -1:], 1)[:, 0]
ps, ds = knn(Fs, excl=True); pr, dr = knn(Fr)
q95 = np.quantile(ds, 0.95)
print(f"sims: kNN P(mk) AUC {np.mean(ps[ismk == 1][:, None] > ps[ismk == 0][None]):.3f}; k-th neighbour distance 95% quantile {q95:.2f}")
print("group | n | median P(mk) [IQR] | frac P(mk)>0.5 | frac OOD (k-dist > sims' 95%) | median P(mk) among in-dist")
for g in ["tent", "spot", "other"]:
    s = grp == g; ind = s & (dr <= q95)
    print(f"{g:5s} | {s.sum():4d} | {np.median(pr[s]):.2f} [{np.quantile(pr[s], .25):.2f},{np.quantile(pr[s], .75):.2f}] | {np.mean(pr[s] > .5):.2f} | {np.mean(dr[s] > q95):.2f} | {np.median(pr[ind]) if ind.any() else np.nan:.2f} (n {ind.sum()})")
