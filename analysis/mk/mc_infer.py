"""Model choice p(M | x), AI vs mk: calibration on held-out sims, controls, and the 2,346 real shells.
argv: RUN_DIR OUT_JSON   (run from project root, venv python; GRAY env = out/gbif/gray)
Sections
  sim      : held-out last shard of each bank (h-matched if the run was): P(mk), true model, regime, log10 h
  integ    : the AI bank predates the IMEX reaction step. Re-simulate AI held-out (theta, xi) with the current
             integrator and compare P(mk): if the classifier keys on integrator artefacts this shifts.
  real     : full set, conditions real / transpose / phase
"""
import json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
from scipy import ndimage as ndi
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk")); sys.path.insert(0, os.path.join(ROOT, "out", "mk", "scripts"))
from morpho.bank import Bank
from morpho.models import MODELS
from morpho.render import RenderConfig, render, standardize, to_bank_uint8
from morpho.simulate import SimConfig, simulate, pattern_score
from train_model_choice import ModelChoice
RUN, OUTF = sys.argv[1:3]
torch.set_num_threads(8); rng = np.random.RandomState(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(0.4)
st = torch.load(f"{RUN}/best.pt", map_location="cpu", weights_only=False); c = st["config"]
names = c["model_names"]; K = len(names); iMK = names.index("mk") if "mk" in names else K - 1;  # scale detector: last class = large h
hlo, hhi = c["h_range"]
net = ModelChoice(K, c["ctx_dim"], c["enc_width"]); net.load_state_dict(st["net"]); net.eval().to(dev)
rcfg = RenderConfig.named(c.get("render", "v2"), out_size=128)


def pmk(X):
    with torch.no_grad():
        return torch.cat([F.softmax(net(X[i:i + 256].to(dev)), -1)[:, iMK].cpu() for i in range(0, len(X), 256)]).numpy()


out = {"run": RUN, "models": names, "h_match": bool(c["h_match"]), "step": st["step"]}
# ---------------- held-out sims
sim = []
SIMS = [b for b in dict.fromkeys([n.split("@")[0] for n in names] + os.environ.get("EXTRA_SIM", "").split(",")) if b]
for m in SIMS:
    nsh = len(Bank("bank", m).fields); va = Bank("bank", m, shards=[nsh - 1])
    meta = torch.load(sorted(p for p in __import__("glob").glob(f"bank/{m}/meta_*.pt"))[nsh - 1], weights_only=False)
    lh = meta["nuis"]["h"].reshape(-1).log10().numpy()
    keep = np.flatnonzero((lh >= hlo) & (lh <= hhi)) if c["h_match"] else np.arange(len(lh))
    sel = np.sort(rng.choice(keep, min(3000, len(keep)), replace=False))
    Fv, Tv = va.get(sel)
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu() for i in range(0, len(Fv), 250)])
    p = pmk(X); reg = va.stab["regime"][sel].numpy()
    for i in range(len(sel)):
        sim.append(dict(m=m, p=round(float(p[i]), 4), regime=int(reg[i]), lh=round(float(lh[sel[i]]), 3)))
    if m == "ai" and "ai" in names:   # integrator control
        ns = sel[:1024]; th = va.log10_theta[ns]
        nu = {kk: meta["nuis"][kk][ns].reshape(-1, 1).to(dev) for kk in ("h", "dt_row", "delta", "ic_amp")}
        cfg = SimConfig(**{kk: meta["sim_cfg"][kk] for kk in ("n_cells", "n_rows", "burn_rows", "max_substeps", "a_max")})
        A, ok, _ = simulate("ai", th.to(dev), nu, cfg, generator=torch.Generator(device=dev).manual_seed(3))
        acc = (ok & (pattern_score(A) > meta["pattern_thr"])).cpu().numpy()
        Xn = render(to_bank_uint8(A[torch.from_numpy(acc).to(dev)]), rcfg, generator=torch.Generator(device=dev).manual_seed(11)).cpu()
        out["integ"] = dict(n=int(len(ns)), accepted_new=int(acc.sum()), p_old=p[:1024][acc].round(4).tolist(), p_new=pmk(Xn).round(4).tolist())
        print(f"integrator control: re-accepted {acc.mean():.2f}; P(mk) old median {np.median(p[:1024][acc]):.3f}  new {np.median(out['integ']['p_new']):.3f}", flush=True)
out["sim"] = sim
for m in SIMS:
    p = np.array([s["p"] for s in sim if s["m"] == m]); print(f"sim {m}: n {len(p)}  median P(mk) {np.median(p):.3f}  frac P(mk)>0.5 {np.mean(p > 0.5):.3f}", flush=True)

# ---------------- real shells
def finish(s):
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(128, 128),
                                        mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99]); return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def crop(r):
    g = ndi.rotate(np.load(os.environ.get("GRAY", "out/gbif/gray") + f"/{r[0]}_{r[1]}.npy"), -r[3], reshape=True, order=1, mode="nearest")
    if r[4]: g = g[::-1]
    a, b, c0, c1 = r[5]; return (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255


def phase_rand(u):
    f = np.fft.fft2(u - u.mean()); ph = np.angle(np.fft.fft2(rng.randn(*u.shape)))
    return np.real(np.fft.ifft2(np.abs(f) * np.exp(1j * ph))) + u.mean()


rows = json.load(open("out/gbif/all3_shells_s0.json")) + json.load(open("out/gbif/all3_shells_s1.json"))
t0 = time.time(); U = np.stack([crop(r) for r in rows]); print(f"cropped {len(U)} in {time.time() - t0:.0f}s", flush=True)
std = lambda A: standardize(torch.from_numpy(np.ascontiguousarray(A).astype(np.float32))[:, None])
res = {"real": pmk(std(U)), "transpose": pmk(std(U.transpose(0, 2, 1))), "phase": pmk(std(np.stack([phase_rand(u) for u in U])))}
out["real"] = [dict(occ=r[0], j=r[1], **{k: round(float(v[i]), 4) for k, v in res.items()}) for i, r in enumerate(rows)]
for k, v in res.items(): print(f"{k}: median P(mk) {np.median(v):.3f}  >0.9 {np.mean(v > 0.9):.3f}  <0.1 {np.mean(v < 0.1):.3f}", flush=True)
json.dump(out, open(OUTF, "w"))
print("done", OUTF, flush=True)
