"""Sim control for the v3 time-arrow classifier: Delta, log B_sym, orientation at FIXED crop aspect alpha.
Run from project root with the venv python.  argv: RUN_DIR"""
import dataclasses, os, sys
import numpy as np, torch, torch.nn.functional as F
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk")); sys.path.insert(0, os.path.join(ROOT, "out", "mk", "scripts"))
from morpho.bank import Bank
from morpho.render import RenderConfig, render
from train_model_choice import ModelChoice
from scipy.special import logsumexp
RUN = sys.argv[1]; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(0.4)
st = torch.load(f"{RUN}/best.pt", map_location="cpu", weights_only=False); c = st["config"]; names = c["model_names"]
net = ModelChoice(len(names), c["ctx_dim"], c["enc_width"]); net.load_state_dict(st["net"]); net.eval().to(dev)
T = lambda X: X.transpose(-1, -2).contiguous()
def logp(X):
    with torch.no_grad():
        return torch.cat([F.log_softmax(net(X[i:i + 256].to(dev)), -1).cpu() for i in range(0, len(X), 256)]).numpy()
ix = {n: i for i, n in enumerate(names)}; bar = lambda n: n[:-2] if n.endswith("~T") else n + "~T"
def stats(z, zT):
    zs = {n: 0.5 * (z[:, ix[n]] + zT[:, ix[bar(n)]]) for n in names}
    ai, mk = "ai_wide", "mk"
    A = lambda m: zs[m] - zs[m + "~T"]
    sym = logsumexp(np.stack([zs[mk], zs[mk + "~T"]]), 0) - logsumexp(np.stack([zs[ai], zs[ai + "~T"]]), 0)
    ori = logsumexp(np.stack([zs[ai], zs[mk]]), 0) - logsumexp(np.stack([zs[ai + "~T"], zs[mk + "~T"]]), 0)
    return A(mk) - A(ai), sym, ori
rng = np.random.RandomState(1); F_ = {}
for bm in ["ai_wide", "mk"]:
    va = Bank("bank", bm, shards=[len(Bank("bank", bm).fields) - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 1500, replace=False)); F_[bm] = (va.get(sel)[0], va.stab["regime"][sel].numpy())
print("alpha | bank: median Delta (frac>0)  log B_sym (frac>0)  orient (frac>0)  || pairwise acc on Delta, on sym", flush=True)
for la in [0.0, 0.3, 0.58, 0.85]:
    cfg = dataclasses.replace(RenderConfig.v3(out_size=128, log10_aspect=(la, la + 1e-6)), p_vflip=c.get("p_vflip", 0.5))
    R = {}
    for bm, (Fv, reg) in F_.items():
        X = torch.cat([render(Fv[i:i + 250].to(dev), cfg, generator=torch.Generator(device=dev).manual_seed(11 + i)).cpu() for i in range(0, len(Fv), 250)])
        R[bm] = stats(logp(X), logp(T(X))) + (reg,)
    line = f"a={10**la:4.1f} |"
    for bm, (d, s, o, reg) in R.items():
        line += f" {bm}: D {np.median(d):+.2f} ({np.mean(d > 0):.2f}) sym {np.median(s):+.2f} ({np.mean(s > 0):.2f}) or {np.median(o):+.1f} ({np.mean(o > 0):.2f}) |"
        if bm == "mk": line += f" mk-stable D {np.median(d[reg == 0]):+.2f} |"
    aucD = np.mean(R["mk"][0][:, None] > R["ai_wide"][0][None]); aucS = np.mean(R["mk"][1][:, None] > R["ai_wide"][1][None])
    print(line + f"| AUC D {aucD:.3f} sym {aucS:.3f}", flush=True)
