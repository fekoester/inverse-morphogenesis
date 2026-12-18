"""Null controls for the real-shell result. argv: MODEL RUN_DIR SHELLS_JSON OUT_JSON  (run from project root)
Question: does the NPE put ANY out-of-distribution image near the Hopf boundary, or is the real-shell posterior specific?
Conditions on the 109 real crops (orientation a):
  real      : the crops as used before
  phase     : 2-D phase randomisation (same amplitude spectrum = same 2nd-order statistics, structure destroyed)
  shuffle   : pixel shuffle (same histogram, white)
  transpose : time/space axes swapped (pattern kept, growth axis wrong)
  pink      : Gaussian random fields with 1/f^2 power (generic natural-image statistics), no relation to shells
Plus a confusion check on held-out rendered simulations: true regime vs posterior P(regime)."""
import json, os, sys
import numpy as np, torch
from scipy import ndimage as ndi
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, 'out', 'mk'))
from morpho.models import MODELS
from morpho.encoder import NPE
from morpho.bank import Bank
sys.path.insert(0, os.path.join(os.getcwd(), 'out', 'real'))
from morpho.render import RenderConfig, render, standardize
RCFG = RenderConfig.named(os.environ.get("RENDER", "v2"), out_size=128)
from morpho.stability import stability_summary
MODEL, RUN, SHF, OUTF = sys.argv[1:5]
torch.set_num_threads(8); torch.manual_seed(0); rng = np.random.RandomState(0)
shells = [dict(occ=r[0], j=r[1], angle=r[3], flipped=bool(r[4]), box=r[5]) for r in json.load(open(SHF))]
P = MODELS[MODEL].prior
NS, NST = 1000, 300


def finish(s):
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(128, 128),
                                        mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99])
    return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def crop(sh):
    g = ndi.rotate(np.load(os.environ.get("GRAY", "out/real/gray") + f"/{sh['occ']}_{sh['j']}.npy"), -sh["angle"], reshape=True, order=1, mode="nearest")
    if sh["flipped"]: g = g[::-1]
    a, b, c0, c1 = sh["box"]
    return (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255


st = torch.load(f"{RUN}/best.pt", map_location="cpu", weights_only=False); c = st["config"]
net = NPE(P.dim, c["ctx_dim"], c["enc_width"], c["flow_layers"], c["bins"]); net.load_state_dict(st["net"]); net.eval()

full = Bank("bank", MODEL); n_sh = len(full.fields)
val = Bank("bank", MODEL, shards=list(range(n_sh - c["val_shards"], n_sh)))
NREF = min(3000, len(val)); NF = 2 * NREF // 3
idx = np.sort(np.random.RandomState(0).choice(len(val), NREF, replace=False))
F, TH = val.get(idx)
with torch.no_grad():
    Xref = torch.cat([render(F[i:i + 250], RCFG, generator=torch.Generator().manual_seed(i)) for i in range(0, len(F), 250)])
    Href = torch.cat([net.encoder(Xref[i:i + 250]) for i in range(0, len(Xref), 250)])
fit, hold = Href[:NF], Href[NF:]
mu = fit.mean(0); C = torch.cov(fit.T); C = C + 1e-3 * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0]); Ci = torch.linalg.inv(C)
maha = lambda h: ((h - mu) @ Ci * (h - mu)).sum(1)
ref_m = np.sort(maha(hold).numpy())

U = np.stack([crop(s) for s in shells])                       # (n,128,128) in [0,1]


def phase_rand(u):
    f = np.fft.fft2(u - u.mean()); ph = np.angle(np.fft.fft2(rng.randn(*u.shape)))
    return np.real(np.fft.ifft2(np.abs(f) * np.exp(1j * ph))) + u.mean()


def pink():
    ky, kx = np.meshgrid(np.fft.fftfreq(128), np.fft.fftfreq(128), indexing="ij"); k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    return np.real(np.fft.ifft2(np.fft.fft2(rng.randn(128, 128)) / k))


COND = {"real": U, "phase": np.stack([phase_rand(u) for u in U]),
        "shuffle": np.stack([rng.permutation(u.ravel()).reshape(u.shape) for u in U]),
        "transpose": np.ascontiguousarray(U.transpose(0, 2, 1)), "pink": np.stack([pink() for _ in U]),
        "highpass": np.stack([u - ndi.gaussian_filter(u, 12) for u in U]),
        "binary": np.stack([(u > np.median(u)).astype(np.float32) for u in U]),
        "hp_binary": np.stack([((u - ndi.gaussian_filter(u, 12)) > 0).astype(np.float32) for u in U])}
if len(sys.argv) > 5: COND = {k: COND[k] for k in sys.argv[5].split(",")}


def post(x):
    with torch.no_grad():
        h = net.encoder(x); th = P.from_unit(net.flow.sample_z(NS, h)[:, 0])
    with torch.enable_grad(): S = stability_summary(MODEL, th[:NST])
    reg = S["regime"].numpy(); mr = S["max_re"].numpy()
    return dict(mean=np.round(th.mean(0).numpy(), 3).tolist(), std=np.round(th.std(0).numpy(), 3).tolist(),
                regime=[round(float((reg == r).mean()), 3) for r in range(4)], max_re_med=round(float(np.median(mr)), 4),
                maha_pct=round(float(np.searchsorted(ref_m, float(maha(h)[0])) / len(ref_m)), 3)), h[0]


out = {"model": MODEL, "ref_maha_q": [float(np.quantile(ref_m, q)) for q in (0.5, 0.9, 0.99)], "cond": {}, "pca": {}}
_, Sv, V = torch.linalg.svd(hold - hold.mean(0), full_matrices=False)
for name, A in COND.items():
    X = standardize(torch.from_numpy(A.astype(np.float32))[:, None]); recs, H = [], []
    for i in range(len(X)):
        r, h = post(X[i:i + 1]); recs.append(r); H.append(h)
    out["cond"][name] = recs; out["pca"][name] = np.round(((torch.stack(H) - hold.mean(0)) @ V[:2].T).numpy(), 2).tolist()
    print(name, "P(Hopf)>0.8:", np.mean([r["regime"][2] > 0.8 for r in recs]), "max_re med:", np.median([r["max_re_med"] for r in recs]), flush=True)

if len(sys.argv) > 6: json.dump(out, open(OUTF, "w")); print("done", flush=True); sys.exit()
# confusion on held-out rendered simulations (ground truth regime from true theta)
NV = 300; Xv = Xref[NF:NF + NV]; Tv = TH[NF:NF + NV]
Tv = torch.as_tensor(np.asarray(Tv), dtype=torch.float32)
with torch.enable_grad(): Sv_ = stability_summary(MODEL, Tv)
sim = []
for i in range(NV):
    r, _ = post(Xv[i:i + 1]); r["true_regime"] = int(Sv_["regime"][i]); r["true_max_re"] = round(float(Sv_["max_re"][i]), 4)
    r["true"] = np.round(Tv[i].numpy(), 3).tolist(); sim.append(r)
out["sim"] = sim
json.dump(out, open(OUTF, "w"), indent=0)
print("done", OUTF, flush=True)
