"""Band test, pass 4: is the AI-like time axis an aspect-ratio (space/time scale) mismatch?
Stretch along space by factor a (zoom, centre crop to 128): line angle tan(theta) -> a*tan(theta), wave speed x a.
Score Delta(a) for real tents/spots/other and for sims. argv: RUN_DIR"""
import sys
sys.argv.append("/dev/null")
src = open("out/mk/mc_band.py").read()
exec(src[src.index('"""', 3) + 3:src.index("# ---------------- sims")])
from scipy.ndimage import zoom, gaussian_filter
src3 = open("out/mk/mc_band3.py").read(); exec(src3[src3.index("def orient_hist"):src3.index("groups = ")])


def stretch(U, a, ax=2):
    if a == 1: return U
    Z = zoom(U, (1, 1, a) if ax == 2 else (1, a, 1), order=1); n = Z.shape[ax]; o = (n - 128) // 2
    return Z[:, :, o:o + 128] if ax == 2 else Z[:, o:o + 128, :]


asp = np.array([(r[5][1] - r[5][0]) / (r[5][3] - r[5][2]) for r in rows])
print(f"crop aspect (rows/cols of the gray crop before finish): median {np.median(asp):.2f} [{np.percentile(asp, 10):.2f},{np.percentile(asp, 90):.2f}]")
sims = {}
for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 1200, replace=False)); Fv, _ = va.get(sel); reg = va.stab["regime"][sel].numpy()
    X = torch.cat([render(Fv[i:i + 200].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu() for i in range(0, len(Fv), 200)])
    Us = std(X[:, 0].numpy())[:, 0].numpy().astype(np.float64)
    sims[f"{bm} all"] = Us
    if bm == "mk": sims["mk stable"] = Us[reg == 0]
print("space-stretch a | median Delta (frac>0)  sym  orient  [vertical-line fraction]")
for a in [1, 1.5, 2, 3, 4]:
    line = f"  a={a:<4}"
    for g in ["tent", "spot", "other"]:
        V = stretch(Ur[grp == g], a); d = D(V); h = orient_hist(V[:80] - V[:80].mean(1, keepdims=True))
        line += f" | {g} {np.median(d['delta']):+.2f} ({np.mean(d['delta'] > 0):.2f}) {np.median(d['sym']):+.2f} {np.median(d['orient']):+.1f} [{np.median(h[:, 0]):.2f}]"
    for g, U in sims.items():
        d = D(stretch(U, a)); line += f" | {g} {np.median(d['delta']):+.2f} ({np.mean(d['delta'] > 0):.2f}) {np.median(d['orient']):+.1f}"
    print(line, flush=True)
print("time-stretch control (zoom along time, a=2): ", end="")
for g in ["tent", "spot"]:
    d = D(stretch(Ur[grp == g], 2, ax=1)); print(f"{g} {np.median(d['delta']):+.2f} ({np.mean(d['delta'] > 0):.2f})  ", end="")
print()
