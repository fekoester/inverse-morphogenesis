"""Pass 5: physically square crops. The production crop spans ~3.8x more shell along space than along time and is
squeezed to 128x128. Here: split the space extent into non-overlapping windows of side = time extent, resize each to 128x128
(isotropic), score, average the symmetrised decomposition over windows per shell. argv: RUN_DIR OUT_NPZ"""
import sys
src = open("out/mk/mc_band.py").read()
exec(src[src.index('"""', 3) + 3:src.index("# ---------------- sims")])
from scipy.ndimage import gaussian_filter
src3 = open("out/mk/mc_band3.py").read(); exec(src3[src3.index("def orient_hist"):src3.index("groups = ")])


def gray(r):
    g = ndi.rotate(np.load(os.environ.get("GRAY", "out/gbif/gray") + f"/{r[0]}_{r[1]}.npy"), -r[3], reshape=True, order=1, mode="nearest")
    return g[::-1] if r[4] else g


W, owner, side = [], [], []
for i, r in enumerate(rows):
    g = gray(r); a, b, c0, c1 = r[5]; L = c1 - c0; k = max(1, (b - a) // L); off = a + ((b - a) - k * L) // 2
    for w in range(k):
        W.append(finish(g[off + w * L: off + (w + 1) * L, c0:c1])); owner.append(i)
    side.append(L)
owner = np.array(owner); side = np.array(side)
Wn = (np.stack(W) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255
Uw = std(Wn)[:, 0].numpy().astype(np.float64)
print(f"square windows: {len(Uw)} from {len(rows)} shells; time-extent side px median {np.median(side):.0f} [{np.percentile(side, 10):.0f},{np.percentile(side, 90):.0f}]")
z, zT = logp(std(Uw)), logp(T(std(Uw)))
zsh = np.stack([z[owner == i].mean(0) for i in range(len(rows))]); zTsh = np.stack([zT[owner == i].mean(0) for i in range(len(rows))])
Q = decomp(zsh, zTsh)       # per-shell, window-averaged logits
Qw = decomp(z, zT)
hv = orient_hist(Uw - Uw.mean(1, keepdims=True))[:, 0]
print("group | squeezed crop: Delta (>0) sym or vert | square windows (shell-avg logits): Delta (>0) Wilcoxon p, sym (>0), or, vert-line frac")
for g in ["tent", "spot", "other"]:
    m = grp == g; mw = np.isin(owner, np.where(m)[0])
    print(f"  {g:5s} n {m.sum():4d} | {np.median(R['orig']['delta'][m]):+.2f} ({np.mean(R['orig']['delta'][m] > 0):.2f}) {np.median(R['orig']['sym'][m]):+.2f} {np.median(R['orig']['orient'][m]):+.1f}"
          f" | {np.median(Q['delta'][m]):+.2f} ({np.mean(Q['delta'][m] > 0):.2f}) p {stats.wilcoxon(Q['delta'][m]).pvalue:.1g}, {np.median(Q['sym'][m]):+.2f} ({np.mean(Q['sym'][m] > 0):.2f}),"
          f" {np.median(Q['orient'][m]):+.1f}, {np.median(hv[mw]):.2f}")
print(f"  tent vs spot (square): sym MW p {stats.mannwhitneyu(Q['sym'][grp == 'tent'], Q['sym'][grp == 'spot']).pvalue:.1g}"
      f"  Delta MW p {stats.mannwhitneyu(Q['delta'][grp == 'tent'], Q['delta'][grp == 'spot']).pvalue:.1g}")
print("  species (n>=10, square): n, median sym, median Delta, frac Delta>0, sign p")
tab = []
for s0 in sorted(set(sp)):
    m = sp == s0
    if m.sum() >= 10:
        kk = int((Q["delta"][m] > 0).sum()); tab.append((s0, m.sum(), np.median(Q["sym"][m]), np.median(Q["delta"][m]), kk / m.sum(), stats.binomtest(kk, int(m.sum())).pvalue))
tab.sort(key=lambda t: -t[3])
for t in tab:
    if t[5] < 0.05 or t[0] in TENT or t[0] in SPOT:
        print(f"   {t[0]:16s} {t[1]:3d} sym {t[2]:+.2f} Delta {t[3]:+.2f} {t[4]:.2f} p={t[5]:.1g}{' *tent' if t[0] in TENT else ' *spot' if t[0] in SPOT else ''}")
np.savez_compressed(OUTF, z=z, zT=zT, owner=owner, sp=sp, grp=grp, **{f"Q_{k}": v for k, v in Q.items()})
print("done", OUTF)
