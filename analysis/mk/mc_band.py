"""Spiral-band hypothesis test for the time-arrow classifier (runs/mc_arrow_v1). venv python, run from root.
argv: RUN_DIR OUT_NPZ.  Image axes: dim 2 = rows = time t, dim 3 = space s.
A spiral band = pattern constant in time at fixed s = vertical stripe = k_t = 0 content ("time-stationary", T-op).
Control = pattern constant in space at fixed t = growth mark = k_s = 0 content ("space-stationary", S-op).
 b_t = var_pixels(mean_t u) / var(u)   (fraction of variance in k_t = 0, DC excluded); b_s likewise.
Ops (then re-standardise):
 T0/S0  subtract the time-mean (space-mean) profile exactly
 TG/SG  subtract a Gaussian(sigma=12 px) smoothing along time (space): tilt/curvature-tolerant band removal
 +bandT/+bandS  insert a real shell's time-mean (space-mean) profile into a sim at that shell's b_t (b_s)."""
import json, os, sys
import numpy as np, torch
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
sys.argv += []
RUN, OUTF = sys.argv[1:3]
exec(open("out/mk/mc_arrow_infer.py").read().split("out = {\"names\"")[0])   # net, logp, render, Bank, rcfg, T, rng
src = open("out/mk/mc_arrow_infer.py").read()
exec(src[src.index("def finish"):src.index("rows = json.load")])               # finish, crop, phase_rand
std = lambda A: standardize(torch.as_tensor(np.ascontiguousarray(A), dtype=torch.float32)[:, None])
iA = next(i for i, n in enumerate(names) if "~" not in n and n != "mk"); iAT = names.index(names[iA] + "~T")
iM, iMT = names.index("mk"), names.index("mk~T"); swap = np.arange(K); swap[[iA, iAT, iM, iMT]] = [iAT, iA, iMT, iM]


def decomp(z, zT):
    zs = 0.5 * (z + zT[:, swap])
    return dict(sym=logsumexp(zs[:, [iM, iMT]], 1) - logsumexp(zs[:, [iA, iAT]], 1),
                delta=(zs[:, iM] - zs[:, iMT]) - (zs[:, iA] - zs[:, iAT]),
                orient=logsumexp(zs[:, [iA, iM]], 1) - logsumexp(zs[:, [iAT, iMT]], 1))


def D(U):  # U: (N,H,W) numpy -> decomposition dict
    X = std(U); return decomp(logp(X), logp(T(X)))


bfrac = lambda U, ax: U.mean(axis=ax, keepdims=True).var(axis=(1, 2)) / U.var(axis=(1, 2))   # ax=1: mean over t -> b_t
OPS = {"orig": lambda U: U,
       "T0": lambda U: U - U.mean(1, keepdims=True), "S0": lambda U: U - U.mean(2, keepdims=True),
       "TG": lambda U: U - gaussian_filter1d(U, 12, axis=1, mode="reflect"),
       "SG": lambda U: U - gaussian_filter1d(U, 12, axis=2, mode="reflect")}

# ---------------- real shells
rows = json.load(open("out/gbif/all3_shells_s0.json")) + json.load(open("out/gbif/all3_shells_s1.json"))
Ur = std(np.stack([crop(r) for r in rows]))[:, 0].numpy().astype(np.float64)
summ = {(str(s["occ"]), int(s["j"])): s["sp"] for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
sp = np.array([summ[(str(r[0]), int(r[1]))] for r in rows])
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus",
        "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
bt_r, bs_r = bfrac(Ur, 1), bfrac(Ur, 2)
R = {k: D(f(Ur)) for k, f in OPS.items()}
print("real shells cropped and scored", flush=True)

# ---------------- sims
S, bt_s, bs_s, sb = {}, [], [], []
for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 3000, replace=False)); Fv, _ = va.get(sel)
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu()
                   for i in range(0, len(Fv), 250)])
    Us = std(X[:, 0].numpy())[:, 0].numpy().astype(np.float64)
    bt_s.append(bfrac(Us, 1)); bs_s.append(bfrac(Us, 2)); sb += [bm] * len(Us)
    for k, f in OPS.items(): S.setdefault(k, []).append(D(f(Us)))
    # insertion: random real shell r, its profile at its own variance fraction
    r = rng.randint(0, len(Ur), len(Us))
    for nm, ax, bb in [("+bandT", 1, bt_r), ("+bandS", 2, bs_r)]:
        P = Ur[r].mean(axis=ax, keepdims=True); P = np.broadcast_to(P, Us.shape)
        vp = P.var(axis=(1, 2)); vs = Us.var(axis=(1, 2)); b = np.clip(bb[r], 1e-4, 0.95)
        lam = np.sqrt(b / (1 - b) * vs / np.maximum(vp, 1e-8))
        S.setdefault(nm, []).append(D(Us + lam[:, None, None] * P))
    print(f"sims {bm} scored", flush=True)
sb = np.array(sb); bt_s, bs_s = np.concatenate(bt_s), np.concatenate(bs_s)
S = {k: {q: np.concatenate([d[q] for d in v]) for q in v[0]} for k, v in S.items()}

# ---------------- report
med = np.median; q = lambda v: f"{med(v):+.2f} ({np.mean(v > 0):.2f})"
print("\n== 1. band variance fraction b_t (time-stationary) / b_s (space-stationary): median [IQR]")
iqr = lambda v: f"{med(v):.3f} [{np.percentile(v, 25):.3f},{np.percentile(v, 75):.3f}]"
for lab, m in [("real tent", grp == "tent"), ("real spot", grp == "spot"), ("real other", grp == "other")]:
    print(f"  {lab:12s} b_t {iqr(bt_r[m])}  b_s {iqr(bs_r[m])}")
for bm in dict.fromkeys(sb): print(f"  sim {bm:8s} b_t {iqr(bt_s[sb == bm])}  b_s {iqr(bs_s[sb == bm])}")
print("  Spearman(Delta, b_t) / (Delta, b_s) on real shells, by group:")
for g in ["tent", "spot", "other", None]:
    m = np.ones(len(grp), bool) if g is None else grp == g
    a, b = stats.spearmanr(R["orig"]["delta"][m], bt_r[m]), stats.spearmanr(R["orig"]["delta"][m], bs_r[m])
    print(f"   {g or 'all':6s} rho_t {a.statistic:+.2f} (p {a.pvalue:.1g})   rho_s {b.statistic:+.2f} (p {b.pvalue:.1g})")
print("\n== 2. removal: median Delta (frac>0) | median log B_sym | median orientation logit")
for k in OPS:
    line = f"  {k:5s}"
    for g in ["tent", "spot", "other"]:
        m = grp == g; line += f" | {g} D {q(R[k]['delta'][m])} sym {med(R[k]['sym'][m]):+.2f} or {med(R[k]['orient'][m]):+.1f}"
    print(line)
print("  paired shift vs orig (tent): " + "  ".join(
    f"{k} {med(R[k]['delta'][grp == 'tent'] - R['orig']['delta'][grp == 'tent']):+.2f} (p {stats.wilcoxon(R[k]['delta'][grp == 'tent'] - R['orig']['delta'][grp == 'tent']).pvalue:.1g})"
    for k in OPS if k != "orig"))
print("  same ops on sims (op-induced bias): median Delta (frac>0) | orientation logit")
for k in S:
    print(f"  {k:7s} " + "  ".join(f"{bm}: D {q(S[k]['delta'][sb == bm])} or {med(S[k]['orient'][sb == bm]):+.1f} sym {med(S[k]['sym'][sb == bm]):+.2f}"
                                   for bm in dict.fromkeys(sb)))
np.savez_compressed(OUTF, bt_r=bt_r, bs_r=bs_r, bt_s=bt_s, bs_s=bs_s, sb=sb, sp=sp, grp=grp,
                    **{f"R_{k}_{q_}": v[q_] for k, v in R.items() for q_ in v}, **{f"S_{k}_{q_}": v[q_] for k, v in S.items() for q_ in v})
print("done", OUTF, flush=True)
