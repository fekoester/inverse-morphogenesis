"""Real-shell inference on einstein. argv: MODEL RUN_DIR SHELLS_JSON OUT_JSON
Downloads GBIF thumbnails to out/real/img, reproduces the crops, runs NPE, writes a JSON summary.
Run from the project root."""
import json, os, sys, time, urllib.request
import numpy as np, torch
from scipy import ndimage as ndi
ROOT = os.getcwd(); sys.path.insert(0, ROOT)
from morpho.models import MODELS, SimNuisancePrior
from morpho.encoder import NPE
from morpho.bank import Bank
from morpho.render import RenderConfig, render, standardize, to_bank_uint8
from morpho.simulate import SimConfig, simulate, pattern_score
from morpho.stability import stability_summary
MODEL, RUN, SHF, OUTF = sys.argv[1:5]
torch.set_num_threads(8); torch.manual_seed(0)
UA = {"User-Agent": "inverse-morphogenesis-research/0.1 (academic shell-pattern study)"}
os.makedirs("out/real/img", exist_ok=True)
shells = [dict(occ=r[0], j=r[1], url=f"https://api.gbif.org/v1/image/cache/500x/occurrence/{r[0]}/media/{r[2]}", angle=r[3],
               flipped=bool(r[4]), box=r[5], u8sum=r[6], species="Conus " + r[7], inst=r[8]) for r in json.load(open(SHF))]
P = MODELS[MODEL].prior
NK = ("h", "dt_row", "delta", "ic_amp")


def finish(s):
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(128, 128),
                                        mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99])
    return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def crop(sh):
    gray = np.load(f"out/real/gray/{sh['occ']}_{sh['j']}.npy")   # written by fetch_gray.py (system python, PIL)
    g = ndi.rotate(gray, -sh["angle"], reshape=True, order=1, mode="nearest")
    if sh["flipped"]: g = g[::-1]
    a, b, c0, c1 = sh["box"]
    u8 = (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8)
    return u8


st = torch.load(f"{RUN}/best.pt", map_location="cpu", weights_only=False); c = st["config"]
net = NPE(5, c["ctx_dim"], c["enc_width"], c["flow_layers"], c["bins"]); net.load_state_dict(st["net"]); net.eval()

# reference embeddings: rendered validation-bank fields
full = Bank("bank", MODEL); n_sh = len(full.fields)
val = Bank("bank", MODEL, shards=list(range(n_sh - c["val_shards"], n_sh)))
NREF = min(3000, len(val)); NF = 2 * NREF // 3
idx = np.random.RandomState(0).choice(len(val), NREF, replace=False)
F, _ = val.get(np.sort(idx))
with torch.no_grad():
    Href = torch.cat([net.encoder(render(F[i:i + 250], RenderConfig(out_size=128), generator=torch.Generator().manual_seed(i)))
                      for i in range(0, len(F), 250)])
fit, hold = Href[:NF], Href[NF:]
mu = fit.mean(0); C = torch.cov(fit.T); C = C + 1e-3 * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0])
Ci = torch.linalg.inv(C)
maha = lambda h: ((h - mu) @ Ci * (h - mu)).sum(1)
ref_m = np.sort(maha(hold).numpy())

U8, ok_ck = [], []
for sh in shells:
    u8 = crop(sh); U8.append(u8); ok_ck.append(abs(int(u8.astype(np.int64).sum()) - sh["u8sum"]) / max(sh["u8sum"], 1))
U8 = torch.from_numpy(np.stack(U8)).float() / 255
X = {"a": standardize(U8[:, None]), "b": standardize(torch.flip(U8, dims=[1])[:, None])}

out = {"model": MODEL, "n": len(shells), "crop_rel_diff_max": float(max(ok_ck)), "crop_rel_diff_med": float(np.median(ok_ck)),
       "ref_maha_q": [float(np.quantile(ref_m, q)) for q in (0.5, 0.9, 0.99)], "shells": []}
sim_seed = 0
H_real = {}
seen = {}
PP_SET = set()
for i, sh in enumerate(shells):
    seen[sh['species']] = seen.get(sh['species'], 0) + 1
    if seen[sh['species']] <= 2: PP_SET.add(i)
for i, sh in enumerate(shells):
    rec = {"occ": sh["occ"], "j": sh["j"], "species": sh["species"], "inst": sh["inst"]}
    for o in "ab":
        x = X[o][i:i + 1]
        with torch.no_grad():
            h = net.encoder(x); th = P.from_unit(net.flow.sample_z(2000, h)[:, 0])
        m = float(maha(h)[0])
        with torch.enable_grad():
            S = stability_summary(MODEL, th[:500])
        reg = S["regime"].numpy(); mr = S["max_re"].numpy()
        rec[o] = dict(maha=round(m, 1), maha_pct=round(float(np.searchsorted(ref_m, m) / len(ref_m)), 3),
                      mean=[round(v, 3) for v in th.mean(0).tolist()], std=[round(v, 3) for v in th.std(0).tolist()],
                      q05=[round(v, 2) for v in th.quantile(0.05, 0).tolist()], q95=[round(v, 2) for v in th.quantile(0.95, 0).tolist()],
                      regime=[round(float((reg == r).mean()), 3) for r in range(4)],
                      max_re_q=[round(float(np.quantile(mr, q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)])
        H_real.setdefault(o, []).append(h[0])
        if o == "a" and i in PP_SET:                   # posterior predictive: 4 theta, best-of-4 xi each
            pp = []
            for k in range(4):
                t = [float(f"{v:.9g}") for v in th[k * 97].tolist()]
                best = None
                for q in range(4):
                    nu = {kk: float(f"{float(v[0]):.9g}") for kk, v in SimNuisancePrior().sample(1, generator=torch.Generator().manual_seed(sim_seed)).items()}
                    A, okk, _ = simulate(MODEL, torch.tensor([t], dtype=torch.float32), {kk: torch.tensor([[nu[kk]]], dtype=torch.float32) for kk in NK},
                                         SimConfig(), generator=torch.Generator().manual_seed(sim_seed))
                    xs = render(to_bank_uint8(A), RenderConfig(out_size=128), generator=torch.Generator().manual_seed(sim_seed))
                    with torch.no_grad(): dd = float((net.encoder(xs) - h).norm())
                    if best is None or dd < best[0]: best = (dd, sim_seed, nu, float(pattern_score(A)[0]), bool(okk[0]))
                    sim_seed += 1
                pp.append(dict(theta=t, seed=best[1], nu=best[2], dist=round(best[0], 3), score=round(best[3], 3), ok=best[4]))
            rec["pp"] = pp
    out["shells"].append(rec)
    if i % 10 == 0: print(i, flush=True)
# typical embedding distance between two renders of simulated images, for scale
with torch.no_grad():
    hh = len(hold) // 2; dref = (hold[:hh] - hold[hh:2 * hh]).norm(dim=1)
Z = torch.cat([hold, torch.stack(H_real["a"]), torch.stack(H_real["b"])])
Zc = Z - hold.mean(0); _, Sv, V = torch.linalg.svd(hold - hold.mean(0), full_matrices=False)
pc = (Zc @ V[:2].T).numpy(); nh = len(hold); nr = len(shells)
out["pca_ref"] = np.round(pc[:min(nh, 400)], 2).tolist(); out["pca_a"] = np.round(pc[nh:nh + nr], 2).tolist(); out["pca_b"] = np.round(pc[nh + nr:], 2).tolist()
out["pca_var2"] = round(float((Sv[:2] ** 2).sum() / (Sv ** 2).sum()), 3)
out["ref_pair_dist_q"] = [round(float(dref.quantile(q)), 3) for q in (0.1, 0.5, 0.9)]
json.dump(out, open(OUTF, "w"), indent=0)
print("done", OUTF)
