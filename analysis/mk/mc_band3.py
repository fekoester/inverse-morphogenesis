"""Band test, pass 3 (diagnostic): (a) 1D spectrum of the band (time-mean) profile, real tents vs sims;
(b) structure-tensor line orientation in space-time after band removal (T0).  theta = angle of line w.r.t. the time axis
(0 = vertical = stationary in time; 90 = horizontal = synchronous in space; between = travelling wave, speed tan(theta) px/row).
argv: RUN_DIR"""
import sys
sys.argv.append("/dev/null")
src = open("out/mk/mc_band.py").read()
exec(src[src.index('"""', 3) + 3:src.index("# ---------------- sims")])
from scipy.ndimage import gaussian_filter


def prof_spec(U):   # centroid of |FFT|^2 of the time-mean profile, in cycles per crop width
    P = U.mean(1); P = P - P.mean(1, keepdims=True); f = np.abs(np.fft.rfft(P, axis=1)) ** 2; k = np.arange(f.shape[1])
    return (f[:, 1:] * k[1:]).sum(1) / f[:, 1:].sum(1)


def orient_hist(U, edges=np.array([0, 15, 35, 55, 75, 90])):
    out = []
    for u in U:
        gt, gs = gaussian_filter(u, 1.5, order=(1, 0)), gaussian_filter(u, 1.5, order=(0, 1))
        Jtt, Jss, Jts = (gaussian_filter(a, 4) for a in (gt * gt, gs * gs, gt * gs))
        l1 = 0.5 * (Jtt + Jss + np.sqrt((Jtt - Jss) ** 2 + 4 * Jts ** 2)); l2 = Jtt + Jss - l1
        w = (l1 - l2)                                    # coherent line energy
        phi = 0.5 * np.arctan2(2 * Jts, Jss - Jtt)       # gradient angle from the space axis
        th = np.abs(np.rad2deg(phi))                     # line direction is perpendicular to the gradient: gradient along s => vertical line => theta 0
        h, _ = np.histogram(th, bins=edges, weights=w); out.append(h / max(h.sum(), 1e-12))
    return np.array(out)


groups = {"real tent": Ur[grp == "tent"], "real spot": Ur[grp == "spot"]}
for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 1200, replace=False)); Fv, _ = va.get(sel); reg = va.stab["regime"][sel].numpy()
    X = torch.cat([render(Fv[i:i + 200].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu() for i in range(0, len(Fv), 200)])
    Us = std(X[:, 0].numpy())[:, 0].numpy().astype(np.float64)
    for rn, r in [("stable", 0), ("Turing", 1), ("Hopf", 2)]:
        if (reg == r).sum() >= 50: groups[f"{bm} {rn}"] = Us[reg == r]
print("band-profile spectral centroid (cycles/crop) | line-energy fraction by angle to time axis, after T0:"
      " [0-15 stationary | 15-35 | 35-55 | 55-75 | 75-90 synchronous]")
for g, U in groups.items():
    c = prof_spec(U); H = orient_hist(U - U.mean(1, keepdims=True))
    print(f"  {g:16s} n {len(U):4d}  centroid {np.median(c):5.1f} [{np.percentile(c, 25):.1f},{np.percentile(c, 75):.1f}]  "
          + " ".join(f"{v:.2f}" for v in np.median(H, 0)) + f"   oblique(15-75) {np.median(H[:, 1:4].sum(1)):.2f}", flush=True)
