"""Posterior-predictive checks for the OE CNN-NPE (runs/ai_oe) on real shells.
For every target image x: K posterior draws theta_k ~ q(theta|x), fresh simulator nuisance xi_k and render nuisance,
simulate + render -> x_k. Reference: K prior-predictive images (random rendered bank fields, i.e. the pattern-conditioned
prior predictive). Discrepancy = 32 spectral/intensity summaries s(.) (spec_npe.feats), standardised by the sim sd.
Targets: informative real shells (IG>1), random non-informative real shells, held-out sims (calibration reference).
argv: N_INF N_NON N_SIM K OUT   (run from project root, venv python)"""
import json, os, sys, time
import numpy as np, torch
from scipy import ndimage as ndi
sys.path.insert(0, os.path.join(os.getcwd(), 'out', 'mk'))
MODEL = os.environ.get('MODEL', 'mk')
from morpho.models import MODELS, SimNuisancePrior
from morpho.encoder import NPE
from morpho.bank import Bank
sys.path.insert(0, os.path.join(os.getcwd(), 'out', 'real'))
from morpho.render import RenderConfig, render, standardize, to_bank_uint8
RCFG = RenderConfig.named(os.environ.get("RENDER", "v2"), out_size=128)
from morpho.simulate import SimConfig, simulate, pattern_score
src = open("out/real/spec_npe.py").read(); ns = {}
exec(src.split("MODEL, SHF, OUT")[0], ns); exec("N = 128\n" + src.split("N = 128\n")[1].split("def render_feats")[0], ns)
feats = ns["feats"]
N_INF, N_NON, N_SIM, K = map(int, sys.argv[1:5]); OUT = sys.argv[5]
torch.manual_seed(0); rs = np.random.RandomState(0); torch.set_num_threads(8)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NK = ("h", "dt_row", "delta", "ic_amp")
st = torch.load(os.environ.get("RUN", "runs/mk_v1") + "/best.pt", map_location="cpu", weights_only=False); c = st["config"]
net = NPE(MODELS[MODEL].prior.dim, c["ctx_dim"], c["enc_width"], c["flow_layers"], c["bins"]); net.load_state_dict(st["net"]); net.eval()
full = Bank("bank", MODEL); nsh = len(full.fields)
tr = Bank("bank", MODEL, shards=list(range(nsh - 1))); va = Bank("bank", MODEL, shards=[nsh - 1]); P = tr.prior
# feature scale from the AI prior-predictive pool, so distances are on the same scale as the AI PPC
fa = Bank("bank", "ai"); tra = Bank("bank", "ai", shards=list(range(len(fa.fields) - 1)))


def finish(s):
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(128, 128), mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99]); return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def crop(r):
    g = ndi.rotate(np.load(f"out/gbif/gray/{r[0]}_{r[1]}.npy"), -r[3], reshape=True, order=1, mode="nearest")
    if r[4]: g = g[::-1]
    a, b, c0, c1 = r[5]; return (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255


# ---- targets
summ = json.load(open(os.environ.get("SUMMARY", "out/gbif/all3_summary_r2.json")))["per_shell"]
shells = {(r[0], r[1]): r for r in json.load(open("out/gbif/all3_shells.json"))}
inf = [s for s in summ if s["ig"] > 1.0]; non = [s for s in summ if s["ig"] < 0.19]
inf = [inf[i] for i in rs.permutation(len(inf))[:N_INF]]; non = [non[i] for i in rs.permutation(len(non))[:N_NON]]
targets = [("inf", s["sp"], crop(shells[(s["occ"], s["j"])]), None) for s in inf] + [("non", s["sp"], crop(shells[(s["occ"], s["j"])]), None) for s in non]
vi = np.sort(rs.choice(len(va), N_SIM, replace=False)); Fv, Tv = va.get(vi)
with torch.no_grad(): Xv = render(Fv, RCFG, generator=torch.Generator().manual_seed(5), return_raw=True)[:, 0].numpy()
targets += [("sim", "sim", Xv[i], np.asarray(Tv[i]).tolist()) for i in range(N_SIM)]
print("targets", len(targets), flush=True)

# ---- reference statistics: sim sd of features, and a prior-predictive pool
pa = np.sort(rs.choice(len(tra), 4000, replace=False)); Fa, _ = tra.get(pa)
with torch.no_grad(): Xa = torch.cat([render(Fa[i:i + 500], RCFG, generator=torch.Generator().manual_seed(100 + i), return_raw=True)[:, 0] for i in range(0, len(Fa), 500)])
Sa = feats(Xa); mu, sd = Sa.mean(0), Sa.std(0).clamp_min(1e-4)
pi = np.sort(rs.choice(len(tr), 4000, replace=False)); Fp, _ = tr.get(pi)
with torch.no_grad(): Xp = torch.cat([render(Fp[i:i + 500], RCFG, generator=torch.Generator().manual_seed(100 + i), return_raw=True)[:, 0] for i in range(0, len(Fp), 500)])
Sp = feats(Xp); Zp = ((Sp - mu) / sd).numpy()

out = []; t0 = time.time(); seed = 10_000
for ti, (kind, sp, x, th_true) in enumerate(targets):
    xin = standardize(torch.from_numpy(x.astype(np.float32))[None, None])
    with torch.no_grad(): th = P.from_unit(net.flow.sample_z(K, net.encoder(xin))[:, 0])
    nu = SimNuisancePrior.for_model(MODELS[MODEL]).sample(K, generator=torch.Generator().manual_seed(seed))
    A, ok, _ = simulate(MODEL, th.to(dev), {k: nu[k].to(dev) for k in NK}, SimConfig(), generator=torch.Generator(device=dev).manual_seed(seed))
    A = A.cpu(); ok = ok.cpu(); score = pattern_score(A).numpy()
    with torch.no_grad(): Xk = render(to_bank_uint8(A), RCFG, generator=torch.Generator().manual_seed(seed), return_raw=True)[:, 0]
    seed += 1
    z = ((feats(torch.from_numpy(x[None].astype(np.float32))) - mu) / sd).numpy()[0]
    Zk = ((feats(Xk) - mu) / sd).numpy()
    good = ok.numpy() & np.isfinite(Zk).all(1)
    Zk = Zk[good]
    pri = Zp[rs.choice(len(Zp), K, replace=False)]
    d_post = np.sqrt(((Zk - z) ** 2).mean(1)); d_pri = np.sqrt(((pri - z) ** 2).mean(1))
    pit = ((Zk < z).mean(0) + 0.5 * (Zk == z).mean(0)).round(3).tolist() if len(Zk) else None   # PP p-value per feature
    rec = dict(kind=kind, sp=sp, n_ok=int(good.sum()), frac_pattern=float((score[ok.numpy()] > 0.05).mean()) if ok.any() else 0.0,
               d_post=float(np.median(d_post)) if len(d_post) else None, d_post_min=float(d_post.min()) if len(d_post) else None,
               d_pri=float(np.median(d_pri)), d_pri_min=float(d_pri.min()), pit=pit, theta_true=th_true,
               theta_mean=th.mean(0).numpy().round(3).tolist())
    out.append(rec)
    if ti < 40 or (kind == "inf" and ti < N_INF and ti % 5 == 0):   # images for the mosaic
        rec["img"] = (x * 255 + .5).astype(np.uint8).tolist() if False else None
        os.makedirs(OUT + "_img", exist_ok=True)
        xr = Xk.numpy(); lo = np.percentile(xr, 1, axis=(1, 2), keepdims=True); hi = np.percentile(xr, 99, axis=(1, 2), keepdims=True)
        np.savez_compressed(f"{OUT}_img/{ti:04d}.npz", real=(x * 255 + .5).astype(np.uint8), pp=(np.clip((xr - lo) / (hi - lo + 1e-6), 0, 1) * 255 + .5).astype(np.uint8)[:6],
                            d=d_post[:6] if len(d_post) >= 6 else d_post, sp=sp, kind=kind)
    if ti % 25 == 0: print(ti, kind, f"d_post {rec['d_post']} d_pri {rec['d_pri']:.2f} ok {rec['n_ok']}  {time.time() - t0:.0f}s", flush=True)
json.dump(out, open(OUT + ".json", "w"))
print("done", time.time() - t0, flush=True)
