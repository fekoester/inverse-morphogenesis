"""Band test, pass 2: profile *swaps* (replace a sim's own k_t=0 / k_s=0 component by a real shell's, at that shell's
variance fraction), random-phase control, shear-tolerant removal on real shells, mk split by regime.
argv: RUN_DIR OUT_NPZ.  Reuses helpers from mc_band.py."""
import sys
src = open("out/mk/mc_band.py").read()
exec(src[src.index('"""', 3) + 3:src.index("# ---------------- sims")])   # net, D, bfrac, OPS, real Ur, bt_r, bs_r, grp, sp, R
rs = np.random.RandomState(1)


def swap_prof(Us, Ureal, ax, b, randphase=False):
    """x' = (x - P_x) + lam * P_r with b_ax(x') = b. ax=1 -> time-mean (column) profile, ax=2 -> space-mean (row) profile."""
    Px = Us.mean(axis=ax, keepdims=True); Xr = Us - Px
    Pr = Ureal.mean(axis=ax, keepdims=True) - Ureal.mean(axis=(1, 2), keepdims=True)
    if randphase:
        f = np.fft.rfft(Pr, axis=3 - ax); ph = np.exp(2j * np.pi * rs.rand(*f.shape)); ph[..., 0] = 1
        f = f * ph if ax == 1 else np.swapaxes(np.swapaxes(f, 1, 2) * np.swapaxes(ph, 1, 2), 1, 2)
        Pr = np.fft.irfft(f, n=Ureal.shape[3 - ax], axis=3 - ax)
    Pr = np.broadcast_to(Pr, Us.shape); vr = Xr.var(axis=(1, 2)); vp = np.maximum(Pr.var(axis=(1, 2)), 1e-8)
    b = np.clip(b, 1e-4, 0.95); lam = np.sqrt(b / (1 - b) * vr / vp)
    return Xr + lam[:, None, None] * Pr


def shear(U, tan):   # shift row t by t*tan pixels (periodic, linear interp) -- per image
    H, W = U.shape[1:]; t = np.arange(H) - H / 2; s = np.arange(W)
    out = np.empty_like(U)
    for i in range(len(U)):
        for r in range(H): out[i, r] = np.interp((s + t[r] * tan[i]) % W, s, U[i, r], period=W)
    return out


# ---- real: shear-tolerant column-profile removal (bands tilted by up to +-10 deg in the crop)
tans = np.tan(np.deg2rad(np.arange(-10, 10.5, 1.0)))
btg = np.stack([bfrac(shear(Ur, np.full(len(Ur), tn)), 1) for tn in tans], 1)
best = tans[btg.argmax(1)]; bt_best = btg.max(1)
Ush = shear(Ur, best); Ush = Ush - Ush.mean(1, keepdims=True); Ush = shear(Ush, -best)
R["Tsh"] = D(Ush)
print("real shear removal done", flush=True)
print(f"  b_t at best shear vs 0: tent {np.median(bt_best[grp == 'tent']):.3f} vs {np.median(bt_r[grp == 'tent']):.3f};"
      f"  |best angle| median {np.median(np.abs(np.rad2deg(np.arctan(best)))):.1f} deg")
for g in ["tent", "spot", "other"]:
    m = grp == g; d = R["Tsh"]["delta"][m] - R["orig"]["delta"][m]
    print(f"  Tsh {g:5s}: Delta {np.median(R['Tsh']['delta'][m]):+.2f} ({np.mean(R['Tsh']['delta'][m] > 0):.2f})  paired shift {np.median(d):+.2f}"
          f"  sym {np.median(R['Tsh']['sym'][m]):+.2f}  or {np.median(R['Tsh']['orient'][m]):+.1f}")

# ---- sims: swaps
tent_idx = np.where(grp == "tent")[0]; res = {}
for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 3000, replace=False)); Fv, _ = va.get(sel)
    reg = va.stab["regime"][sel].numpy()
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu()
                   for i in range(0, len(Fv), 250)])
    Us = std(X[:, 0].numpy())[:, 0].numpy().astype(np.float64)
    r = rs.choice(tent_idx, len(Us))            # donor = a real tent shell
    Ur_d = Ur[r]
    cond = {"orig": Us,
            "swapT": swap_prof(Us, Ur_d, 1, bt_r[r]),                       # real tent's band profile replaces sim's
            "swapT_rp": swap_prof(Us, Ur_d, 1, bt_r[r], randphase=True),     # same 1D power spectrum, random phases
            "swapT_onS": swap_prof(Us, np.swapaxes(Ur_d, 1, 2), 2, bt_r[r]),   # same profile & fraction, put on the space-mean axis
            "swapS": swap_prof(Us, Ur_d, 2, bs_r[r]),                       # real tent's (weak) row profile replaces sim's
            "swapTS": swap_prof(swap_prof(Us, Ur_d, 1, bt_r[r]), Ur_d, 2, bs_r[r])}
    cond["swapT>T0"] = cond["swapT"] - cond["swapT"].mean(1, keepdims=True)
    for k, U in cond.items(): res[(bm, k)] = D(U)
    res[(bm, "reg")] = reg; res[(bm, "bt")] = bfrac(Us, 1); res[(bm, "bs")] = bfrac(Us, 2)
    print(f"sims {bm} done", flush=True)

T_ = grp == "tent"
print(f"\nreal tents: Delta {np.median(R['orig']['delta'][T_]):+.2f}  sym {np.median(R['orig']['sym'][T_]):+.2f}  or {np.median(R['orig']['orient'][T_]):+.1f}"
      f"  b_t {np.median(bt_r[T_]):.3f}  b_s {np.median(bs_r[T_]):.3f}")
for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    reg = res[(bm, "reg")]
    for rn, m in [("all", np.ones(len(reg), bool)), ("stable", reg == 0), ("Turing", reg == 1), ("Hopf", reg == 2)]:
        if m.sum() < 50: continue
        print(f"{bm} {rn} (n {m.sum()}): b_t {np.median(res[(bm, 'bt')][m]):.3f}  b_s {np.median(res[(bm, 'bs')][m]):.3f}")
        for k in ["orig", "swapT", "swapT_rp", "swapT_onS", "swapS", "swapTS", "swapT>T0"]:
            d = res[(bm, k)]
            print(f"   {k:10s} Delta {np.median(d['delta'][m]):+.2f} ({np.mean(d['delta'][m] > 0):.2f})  sym {np.median(d['sym'][m]):+.2f}  or {np.median(d['orient'][m]):+.1f}")
np.savez_compressed(OUTF, best=best, bt_best=bt_best, **{f"R_Tsh_{q_}": R["Tsh"][q_] for q_ in R["Tsh"]},
                    **{f"S_{bm}_{k}_{q_}": v[q_] for (bm, k), v in res.items() if isinstance(v, dict) for q_ in v},
                    **{f"S_{bm}_{k}": v for (bm, k), v in res.items() if not isinstance(v, dict)})
print("done", OUTF, flush=True)
