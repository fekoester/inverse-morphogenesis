"""Evaluate a trained spectral NPE (spec_npe.py output) on real crops from a given gray dir, plus nulls.
argv: MODEL SPEC_PT SHELLS_JSON GRAY_DIR OUT_JSON   (run from project root; venv python)"""
import json, os, sys, time
import numpy as np, torch
from scipy import ndimage as ndi
sys.path.insert(0, os.getcwd())
src = open("out/real/spec_npe.py").read()
ns = {}
exec(src.split("def render_feats")[0].split("MODEL, SHF, OUT")[0], ns)                 # imports + nothing else
exec("N = 128\n" + src.split("N = 128\n")[1].split("def render_feats")[0], ns)        # feats() and masks
exec("class SpecNPE" + src.split("class SpecNPE")[1].split("net = SpecNPE")[0], ns)
exec("def finish" + src.split("def finish")[1].split("def crop")[0], ns)
feats, SpecNPE, finish = ns["feats"], ns["SpecNPE"], ns["finish"]
from morpho.bank import Bank
from morpho.stability import stability_summary
MODEL, PT, SHF, GRAY, OUTF = sys.argv[1:6]
torch.set_num_threads(int(os.environ.get("NT", 6))); torch.manual_seed(0); rs = np.random.RandomState(0)
N = 128
st = torch.load(PT, map_location="cpu", weights_only=False)
mu, sd = st["mu"], st["sd"]
net = SpecNPE(32); net.load_state_dict(st["net"]); net.eval()
prior = Bank("bank", MODEL).prior
nz = lambda x: (x - mu) / sd


def post(xf, n=1000, nst=300):
    with torch.no_grad(): th = prior.from_unit(net.flow.sample_z(n, net.enc(nz(xf)))[:, 0])
    with torch.enable_grad(): S = stability_summary(MODEL, th[:nst])
    reg = S["regime"].numpy(); mr = S["max_re"].numpy()
    return dict(mean=th.mean(0).numpy().round(3).tolist(), std=th.std(0).numpy().round(3).tolist(),
                regime=[round(float((reg == r).mean()), 3) for r in range(4)], max_re_med=round(float(np.median(mr)), 4))


def crop(r):
    g = ndi.rotate(np.load(f"{GRAY}/{r[0]}_{r[1]}.npy"), -r[3], reshape=True, order=1, mode="nearest")
    if r[4]: g = g[::-1]
    a, b, c0, c1 = r[5]; return (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255


t0 = time.time()
shells = json.load(open(SHF))
U = torch.from_numpy(np.stack([crop(r) for r in shells]))
ky2, kx2 = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij"); k2 = np.hypot(kx2, ky2); k2[0, 0] = 1
pink = torch.from_numpy(np.stack([np.real(np.fft.ifft2(np.fft.fft2(rs.randn(N, N)) / k2)) for _ in range(len(U))]).astype(np.float32))
out = {"real_feat_z": nz(feats(U)).numpy().round(2).tolist(), "cond": {}}
np.save(OUTF.replace(".json", "_crops.npy"), (U.numpy() * 255 + .5).astype(np.uint8))
conds = os.environ.get("CONDS", "real,transpose,pink").split(",")
for name in conds:
    pb = (pink > pink.flatten(1).median(1).values[:, None, None]).float()
    pbb = torch.from_numpy(np.stack([ndi.gaussian_filter(p, 1.0) for p in pb.numpy()]))
    X = {"real": U, "transpose": U.transpose(1, 2).contiguous(), "pink": pink, "pink_bin": pb, "pink_bin_blur": pbb}[name]
    Fx = feats(X); rec = [post(Fx[i:i + 1]) for i in range(len(Fx))]
    out["cond"][name] = rec
    print(name, "P(Hopf)>.8", np.mean([r["regime"][2] > .8 for r in rec]).round(2), "regimes", np.mean([r["regime"] for r in rec], 0).round(2),
          "max_re med", np.median([r["max_re_med"] for r in rec]).round(3), f"{time.time() - t0:.0f}s", flush=True)
json.dump(out, open(OUTF, "w"))
print("done", flush=True)
