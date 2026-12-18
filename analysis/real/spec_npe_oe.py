"""Spectral-summary NPE (CPU). argv: MODEL SHELLS_JSON OUT_PREFIX [N_TRAIN]
Instead of a CNN on pixels, condition the flow on 32 interpretable, rendering-robust summaries of the
time x space pattern: log power in 8 radial x 3 orientation bins of the 2-D spectrum (orientation folded, so
left/right oblique waves are identified, as the renderer's random h-flip requires), 5 intensity quantiles,
mid-tone fraction, edge density, lowest-mode power. Trains on renders of the bank, evaluates on held-out sims,
the 109 real crops and two nulls (pink noise, pixel shuffle). Run from the project root."""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
from scipy import ndimage as ndi
sys.path.insert(0, os.getcwd())
from morpho.bank import Bank
from morpho.render import RenderConfig, render
from morpho.flows import ConditionalNSF
from morpho.stability import stability_summary
MODEL, SHF, OUT = sys.argv[1:4]
NTR = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
torch.set_num_threads(int(os.environ.get("NT", 12))); torch.manual_seed(0); rs = np.random.RandomState(0)
N = 128
ky, kx = torch.meshgrid(torch.fft.fftfreq(N) * N, torch.fft.fftfreq(N) * N, indexing="ij")
kr = torch.sqrt(kx ** 2 + ky ** 2); ang = torch.atan2(ky.abs(), kx.abs())          # 0 = varies along space only, pi/2 = along time only
RE = [1.5, 3, 5, 8, 12, 18, 27, 40, 64]; AE = [0, np.pi / 6, np.pi / 3, np.pi / 2 + 1e-6]
MASKS = torch.stack([((kr >= RE[i]) & (kr < RE[i + 1]) & (ang >= AE[j]) & (ang < AE[j + 1])).float()
                     for i in range(8) for j in range(3)])                         # (24,N,N)
HANN = torch.outer(torch.hann_window(N, periodic=False), torch.hann_window(N, periodic=False))


def feats(x):                                    # x: (b,N,N) raw intensities
    b = x.shape[0]; f = x.reshape(b, -1)
    lo = f.quantile(0.01, dim=1, keepdim=True); hi = f.quantile(0.99, dim=1, keepdim=True)
    u = ((f - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1).reshape(b, N, N)
    q = u.reshape(b, -1).quantile(torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]), dim=1).T
    mid = ((u > 0.25) & (u < 0.75)).float().mean((1, 2))[:, None]
    gy, gx = torch.gradient(u, dim=(1, 2)); edge = (torch.sqrt(gx ** 2 + gy ** 2) > 0.15).float().mean((1, 2))[:, None]
    P = torch.fft.fft2((u - u.mean((1, 2), keepdim=True)) * HANN).abs() ** 2; P[:, 0, 0] = 0
    tot = P.sum((1, 2)) + 1e-9
    band = torch.einsum("bxy,mxy->bm", P, MASKS) / tot[:, None]
    low = (P * (kr <= 1.5)).sum((1, 2)) / tot
    return torch.cat([torch.log10(band + 1e-7), q, mid, edge, torch.log10(low + 1e-7)[:, None]], 1)


def render_feats(bank, idx, seed):
    F, TH = bank.get(np.sort(idx)); out = []
    for i in range(0, len(F), 500):
        with torch.no_grad():
            x = render(F[i:i + 500], RenderConfig(out_size=N), generator=torch.Generator().manual_seed(seed + i), return_raw=True)[:, 0]
        out.append(feats(x))
    return torch.cat(out), torch.as_tensor(np.asarray(TH), dtype=torch.float32)


t0 = time.time()
full = Bank("bank", MODEL); nsh = len(full.fields)
tr = Bank("bank", MODEL, shards=list(range(nsh - 1))); va = Bank("bank", MODEL, shards=[nsh - 1])
prior = tr.prior
Xtr, Ttr = render_feats(tr, rs.choice(len(tr), min(NTR, len(tr)), replace=False), 0)
# ---- outlier exposure: null images whose theta label is drawn from the bank marginal (=> Bayes-optimal q = prior on them)
EPS = float(os.environ.get("EPS", 0.15)); nn_ = int(EPS / (1 - EPS) * len(Xtr))
def null_imgs(n, seed):
    r = np.random.RandomState(seed); kk = np.hypot(*np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")); kk[0, 0] = 1
    out = []
    Fn, _ = tr.get(np.sort(r.choice(len(tr), max(1, n // 4), replace=False)))
    with torch.no_grad(): sims = render(Fn, RenderConfig(out_size=N), generator=torch.Generator().manual_seed(seed), return_raw=True)[:, 0].numpy()
    for i in range(n):
        kind = i % 4
        if kind == 3:                                   # phase-randomised render: realistic spectrum, structure destroyed
            u = sims[(i // 4) % len(sims)]; a = np.abs(np.fft.fft2(u)); ph = np.angle(np.fft.fft2(r.randn(N, N)))
            x = np.real(np.fft.ifft2(a * np.exp(1j * ph)))
        else:
            beta = r.uniform(1, 3); x = np.real(np.fft.ifft2(np.fft.fft2(r.randn(N, N)) * kk ** (-beta / 2)))
            if kind >= 1: x = (x > np.median(x)).astype(np.float64)           # binarised: sharp, Porod-like fronts
            if kind == 2: x = ndi.gaussian_filter(x, r.uniform(0.5, 2.0))       # binarised + blur
        out.append(x.astype(np.float32))
    return feats(torch.from_numpy(np.stack(out)))
Xnull = torch.cat([null_imgs(min(2000, nn_ - i), 777 + i) for i in range(0, nn_, 2000)])
Tnull = Ttr[torch.from_numpy(rs.permutation(len(Ttr))[:nn_] % len(Ttr))]
Xtr, Ttr = torch.cat([Xtr, Xnull]), torch.cat([Ttr, Tnull])
print(f"outlier exposure: eps={EPS}, {nn_} null samples", flush=True)
Xva, Tva = render_feats(va, rs.choice(len(va), min(4000, len(va)), replace=False), 10 ** 7)
print(f"features {Xtr.shape} {Xva.shape} in {time.time() - t0:.0f}s", flush=True)
mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-4)
nz = lambda x: (x - mu) / sd


class SpecNPE(nn.Module):
    def __init__(self, din, ctx=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, ctx))
        self.flow = ConditionalNSF(5, ctx, 6, 8, 128)


net = SpecNPE(Xtr.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
Ztr, Zva = prior.to_unit(Ttr), prior.to_unit(Tva); Xn, Xvn = nz(Xtr), nz(Xva)
STEPS = int(os.environ.get("STEPS", 12000)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS, pct_start=0.05)
best, best_state = 1e9, None
for s in range(STEPS):
    i = torch.randint(0, len(Xn), (512,))
    loss = -net.flow.log_prob_z(Ztr[i], net.enc(Xn[i])).mean()
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
    if (s + 1) % 1000 == 0:
        net.eval()
        with torch.no_grad(): v = -net.flow.log_prob_z(Zva, net.enc(Xvn)).mean().item()
        net.train()
        if v < best: best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
        print(f"step {s + 1} train {loss.item():.3f} val {v:.3f}  {time.time() - t0:.0f}s", flush=True)
net.load_state_dict(best_state); net.eval()
torch.save({"net": best_state, "mu": mu, "sd": sd, "val_nll": best}, OUT + ".pt")


def post(xf, n=1000, nst=300):
    with torch.no_grad(): th = prior.from_unit(net.flow.sample_z(n, net.enc(nz(xf)))[:, 0])
    with torch.enable_grad(): S = stability_summary(MODEL, th[:nst])
    reg = S["regime"].numpy(); mr = S["max_re"].numpy()
    return dict(mean=th.mean(0).numpy().round(3).tolist(), std=th.std(0).numpy().round(3).tolist(),
                regime=[round(float((reg == r).mean()), 3) for r in range(4)], max_re_med=round(float(np.median(mr)), 4))


# held-out sims
with torch.enable_grad(): Sv = stability_summary(MODEL, Tva[:min(300, len(Tva))])
sim = []
NS = min(300, len(Tva))
for i in range(NS):
    r = post(Xva[i:i + 1]); r.update(true=Tva[i].numpy().round(3).tolist(), true_regime=int(Sv["regime"][i]), true_max_re=round(float(Sv["max_re"][i]), 4)); sim.append(r)
# real crops + nulls
shells = json.load(open(SHF))


def finish(s):
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(N, N), mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99]); return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def crop(r):
    g = ndi.rotate(np.load(os.environ.get("GRAY", "out/real/gray") + f"/{r[0]}_{r[1]}.npy"), -r[3], reshape=True, order=1, mode="nearest")
    if r[4]: g = g[::-1]
    a, b, c0, c1 = r[5]; return (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255


U = torch.from_numpy(np.stack([crop(r) for r in shells]))
ky2, kx2 = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij"); k2 = np.hypot(kx2, ky2); k2[0, 0] = 1
pink = torch.from_numpy(np.stack([np.real(np.fft.ifft2(np.fft.fft2(rs.randn(N, N)) / k2)) for _ in range(len(U))]).astype(np.float32))
shuf = torch.from_numpy(np.stack([rs.permutation(u.ravel()).reshape(N, N) for u in U.numpy()]))
out = {"val_nll": best, "feat_names": [f"P_r{i}_a{j}" for i in range(8) for j in range(3)] + ["q10", "q25", "q50", "q75", "q90", "mid", "edge", "low"], "sim": sim, "cond": {}}
Fr = feats(U)
out["real_feat_z"] = ((Fr - mu) / sd).numpy().round(2).tolist()
dm = lambda F: (((F - mu) / sd) ** 2).sum(1)                                     # diagonal Mahalanobis in feature space
ref = np.sort(dm(Xva).numpy())
pb = (pink > pink.flatten(1).median(1).values[:, None, None]).float()
for name, X in [("real", U), ("transpose", U.transpose(1, 2).contiguous()), ("pink", pink), ("pink_bin", pb), ("shuffle", shuf)]:
    Fx = feats(X); rec = []
    for i in range(len(Fx)):
        r = post(Fx[i:i + 1]); r["maha_pct"] = round(float(np.searchsorted(ref, float(dm(Fx[i:i + 1])[0])) / len(ref)), 3); rec.append(r)
    out["cond"][name] = rec
    print(name, "P(Hopf)>.8", np.mean([r["regime"][2] > .8 for r in rec]).round(2), "regimes", np.mean([r["regime"] for r in rec], 0).round(2),
          "max_re med", np.median([r["max_re_med"] for r in rec]).round(3), "maha_pct med", np.median([r["maha_pct"] for r in rec]).round(2), flush=True)
tr_ = np.array([r["true_regime"] for r in sim]); pr_ = np.array([r["regime"] for r in sim])
print("sim regime detection", [round(float(pr_[tr_ == g, g].mean()), 2) for g in range(3)],
      "max_re r", round(float(np.corrcoef([r["true_max_re"] for r in sim], [r["max_re_med"] for r in sim])[0, 1]), 3),
      "R2", [round(float(1 - ((Tva[:NS, i].numpy() - np.array([r["mean"][i] for r in sim])) ** 2).mean() / Tva[:NS, i].numpy().var()), 2) for i in range(5)])
json.dump(out, open(OUT + ".json", "w"))
print("done", time.time() - t0, flush=True)
