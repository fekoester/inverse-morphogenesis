"""Pass 6: sim-side resolution controls. Down-sample by 2 along time / space / both, then up-sample back (bilinear, antialias),
mimicking the photo pipeline (time extent ~65 px -> 128, space ~244 px -> 128). argv: RUN_DIR"""
import sys
sys.argv.append("/dev/null")
src = open("out/mk/mc_band.py").read()
exec(src[src.index('"""', 3) + 3:src.index("# ---------------- real shells")])
import torch.nn.functional as Fn


def blur(U, ft, fs):
    X = torch.as_tensor(U, dtype=torch.float32)[:, None]; H, W_ = X.shape[2:]
    Y = Fn.interpolate(X, size=(int(H / ft), int(W_ / fs)), mode="bilinear", antialias=True, align_corners=False)
    return Fn.interpolate(Y, size=(H, W_), mode="bilinear", align_corners=False)[:, 0].numpy().astype(np.float64)


for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 2000, replace=False)); Fv, _ = va.get(sel); reg = va.stab["regime"][sel].numpy()
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu() for i in range(0, len(Fv), 250)])
    Us = std(X[:, 0].numpy())[:, 0].numpy().astype(np.float64)
    for nm, ft, fs in [("orig", 1, 1), ("time x2 blur", 2, 1), ("space x2 blur", 1, 2), ("both x2 blur", 2, 2), ("time x3 blur", 3, 1), ("both x3 blur", 3, 3)]:
        d = D(blur(Us, ft, fs) if ft * fs > 1 else Us)
        for rn, m in [("all", np.ones(len(reg), bool))] + ([("stable", reg == 0)] if bm == "mk" else []):
            print(f"  {bm:8s} {rn:6s} {nm:14s} Delta {np.median(d['delta'][m]):+.2f} ({np.mean(d['delta'][m] > 0):.2f})  sym {np.median(d['sym'][m]):+.2f}"
                  f"  orient {np.median(d['orient'][m]):+.1f}  P(correct axis)>0.5 {np.mean(d['orient'][m] > 0):.2f}", flush=True)
