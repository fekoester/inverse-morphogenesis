"""Nearest simulated neighbours of real crops in encoder space. argv: MODEL RUN_DIR SHELLS_JSON OUT_PREFIX
Writes OUT_PREFIX.npz (real crops, NN renders, NN meta) and OUT_PREFIX.json (stats). Run from project root."""
import json, os, sys
import numpy as np, torch
from scipy import ndimage as ndi
sys.path.insert(0, os.getcwd())
from morpho.encoder import NPE
from morpho.bank import Bank
from morpho.render import RenderConfig, render, standardize
MODEL, RUN, SHF, OUT = sys.argv[1:5]
torch.set_num_threads(8)
raw = json.load(open(SHF))
shells = [dict(occ=r[0], j=r[1], angle=r[3], flipped=bool(r[4]), box=r[5], sp=r[7]) for r in raw]


def finish(s):
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(128, 128),
                                        mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99])
    return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def crop(sh):
    g = ndi.rotate(np.load(f"out/real/gray/{sh['occ']}_{sh['j']}.npy"), -sh["angle"], reshape=True, order=1, mode="nearest")
    if sh["flipped"]: g = g[::-1]
    a, b, c0, c1 = sh["box"]
    return (finish(g[a:b, c0:c1]) * 255 + 0.5).astype(np.uint8).astype(np.float32) / 255


st = torch.load(f"{RUN}/best.pt", map_location="cpu", weights_only=False); c = st["config"]
net = NPE(5, c["ctx_dim"], c["enc_width"], c["flow_layers"], c["bins"]); net.load_state_dict(st["net"]); net.eval()
full = Bank("bank", MODEL); n_sh = len(full.fields)
val = Bank("bank", MODEL, shards=list(range(n_sh - c["val_shards"], n_sh)))
N = min(6000, len(val)); idx = np.sort(np.random.RandomState(1).choice(len(val), N, replace=False))
F, TH = val.get(idx)
with torch.no_grad():
    Xr = torch.cat([render(F[i:i + 250], RenderConfig(out_size=128), generator=torch.Generator().manual_seed(10_000 + i), return_raw=True)
                    for i in range(0, N, 250)])
    Hs = torch.cat([net.encoder(standardize(Xr[i:i + 250])) for i in range(0, N, 250)])
    U = torch.from_numpy(np.stack([crop(s) for s in shells]))[:, None]
    Hr = net.encoder(standardize(U))
D = torch.cdist(Hr, Hs); dnn, inn = D.topk(4, largest=False)
Dss = torch.cdist(Hs[:1000], Hs); Dss[torch.arange(1000), torch.arange(1000)] = 1e9; dss = Dss.min(1).values
reg = val.stab["regime"][idx].numpy(); mr = val.stab["max_re"][idx].numpy()
sc = torch.cat([m for m in [torch.load(p, weights_only=False)["score"] for p in sorted((__import__("pathlib").Path("bank") / MODEL).glob("meta_*.pt"))][n_sh - c["val_shards"]:]])[idx].numpy()
nn_reg = reg[inn.numpy()]; nn_mr = mr[inn.numpy()]; nn_sc = sc[inn.numpy()]
# hub check: how concentrated are the NN sets? (a few sims serving as NN for many shells = default region)
u, cnt = np.unique(inn[:, 0].numpy(), return_counts=True)
out = dict(n_sim=N, sim_nn_dist_q=[float(np.quantile(dss.numpy(), q)) for q in (0.1, 0.5, 0.9)],
           real_nn_dist_q=[float(np.quantile(dnn[:, 0].numpy(), q)) for q in (0.1, 0.5, 0.9)],
           nn_regime_frac=[float((nn_reg == r).mean()) for r in range(4)], sim_regime_frac=[float((reg == r).mean()) for r in range(4)],
           nn_maxre_med=float(np.median(nn_mr[nn_reg == 2])) if (nn_reg == 2).any() else None,
           sim_hopf_maxre_q=[float(np.quantile(mr[reg == 2], q)) for q in (0.1, 0.5, 0.9)],
           nn_score_q=[float(np.quantile(nn_sc, q)) for q in (0.1, 0.5, 0.9)], sim_score_q=[float(np.quantile(sc, q)) for q in (0.1, 0.5, 0.9)],
           n_unique_nn1=int(len(u)), top_hub_counts=sorted(cnt.tolist())[-5:])
json.dump(out, open(OUT + ".json", "w"), indent=1); print(json.dumps(out))
seen, pick = set(), []
for i, s in enumerate(shells):
    if s["sp"] not in seen: seen.add(s["sp"]); pick.append(i)
np.savez_compressed(OUT + ".npz", real=(U[pick, 0].numpy() * 255).astype(np.uint8),
                    nn=(Xr[inn[pick].reshape(-1), 0].numpy().reshape(len(pick), 4, 128, 128) * 255).astype(np.uint8),
                    dist=dnn[pick].numpy(), reg=nn_reg[pick], mr=nn_mr[pick], th=TH[inn[pick].reshape(-1)].numpy().reshape(len(pick), 4, 5),
                    sp=np.array([shells[i]["sp"] for i in pick]))
print("saved")
