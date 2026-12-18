"""Time-arrow model choice: 4-class classifier {ai, ai~T, mk, mk~T}; logits for held-out sims and the real shells.
Run from project root with the venv python.  argv: RUN_DIR OUT_NPZ
Saves log-softmax z(x) and z(x^T) (and z of the time-reversed image) so the report can symmetrise:
  zs_c(x) = (z_c(x) + z_cbar(x^T)) / 2,   cbar = c with ~T toggled."""
import dataclasses, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage as ndi

ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk")); sys.path.insert(0, os.path.join(ROOT, "out", "mk", "scripts"))
from morpho.bank import Bank
from morpho.render import RenderConfig, render, standardize
from train_model_choice import ModelChoice

RUN, OUTF = sys.argv[1:3]
torch.set_num_threads(8); rng = np.random.RandomState(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(0.4)
st = torch.load(f"{RUN}/best.pt", map_location="cpu", weights_only=False); c = st["config"]
names = c["model_names"]; K = len(names)
net = ModelChoice(K, c["ctx_dim"], c["enc_width"]); net.load_state_dict(st["net"]); net.eval().to(dev)
rcfg = RenderConfig.named(c.get("render", "v2"), out_size=128)
if c.get("p_vflip") is not None: rcfg = dataclasses.replace(rcfg, p_vflip=c["p_vflip"])
T = lambda X: X.transpose(-1, -2).contiguous()


def logp(X):
    with torch.no_grad():
        return torch.cat([F.log_softmax(net(X[i:i + 256].to(dev)), -1).cpu() for i in range(0, len(X), 256)]).numpy()


out = {"names": np.array(names), "step": st["step"]}
# ---------------- held-out sims (true orientation; x^T gives the transposed classes)
zs, zsT, lab, reg = [], [], [], []
for bm in dict.fromkeys(n.partition("~")[0] for n in names):
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 3000, replace=False))
    Fv, _ = va.get(sel)
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu() for i in range(0, len(Fv), 250)])
    zs.append(logp(X)); zsT.append(logp(T(X))); lab += [bm] * len(sel); reg.append(va.stab["regime"][sel].numpy())
    print(f"sims {bm}: {len(sel)}", flush=True)
out |= dict(sim_z=np.concatenate(zs), sim_zT=np.concatenate(zsT), sim_bank=np.array(lab), sim_regime=np.concatenate(reg))


# ---------------- real shells (same crops as mc_infer.py)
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
Xr = std(U); Xp = std(np.stack([phase_rand(u) for u in U]))
out |= dict(real_z=logp(Xr), real_zT=logp(T(Xr)), real_zR=logp(torch.flip(Xr, dims=[2])),
            phase_z=logp(Xp), phase_zT=logp(T(Xp)),
            occ=np.array([r[0] for r in rows]), j=np.array([r[1] for r in rows]))
np.savez_compressed(OUTF, **out)
print("done", OUTF, flush=True)
