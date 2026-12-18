"""Example clean fields and their v3 renders for figures. Venv python, run from project root."""
import sys, numpy as np, torch
sys.path.insert(0, "out/release/repo")
from morpho.bank import Bank
from morpho.render import RenderConfig, render
rs = np.random.RandomState(3); out = {}
for bm, regs in [("ai_wide", {"stable": 0, "turing": 1, "hopf": 2}), ("mk", {"stable": 0, "hopf": 2})]:
    va = Bank("bank", bm, shards=[len(Bank("bank", bm).fields) - 1]); reg = va.stab["regime"].numpy()
    for nm, r in regs.items():
        idx = np.sort(rs.choice(np.where(reg == r)[0], 12, replace=False)); F, TH = va.get(idx)
        X = render(F, RenderConfig.v3(out_size=128), generator=torch.Generator().manual_seed(1))
        out[f"{bm}_{nm}_field"] = F.numpy().astype(np.uint8); out[f"{bm}_{nm}_theta"] = np.asarray(TH, dtype=np.float32)
        out[f"{bm}_{nm}_render"] = (np.clip((X[:, 0].numpy() - X[:, 0].numpy().min((1, 2), keepdims=True)) /
                                     np.ptp(X[:, 0].numpy(), axis=(1, 2), keepdims=True), 0, 1) * 255).astype(np.uint8)
np.savez_compressed("out/release/sim_examples.npz", **out); print({k: v.shape for k, v in out.items()})
