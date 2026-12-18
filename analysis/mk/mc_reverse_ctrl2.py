"""mc_reverse_ctrl, part 2: Wilcoxon p for real-shell R under each decomposition, and the same decomposition on sims
(scale reference: how much of the mk sims' R survives high-passing). argv: RUN_DIR unused"""
import json, os, sys
import numpy as np, torch
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk")); sys.path.insert(0, os.path.join(ROOT, "out", "mk", "scripts"))
src = open("out/mk/mc_arrow_infer.py").read(); exec(src[:src.index("out = {")]); exec(src[src.index("def finish"):src.index("def phase_rand")])
iM = names.index("mk"); iA = names.index("ai_wide"); lg = lambda z: z[:, iM] - z[:, iA]
S = lambda A: standardize(torch.from_numpy(np.ascontiguousarray(A).astype(np.float32))[:, None])
fl = lambda A: A[:, ::-1]
def decomp(U):
    L = np.stack([ndi.gaussian_filter(u, 12) for u in U]); H = U - L; R = lambda A, B: lg(logp(S(A))) - lg(logp(S(B)))
    return {"full": R(U, fl(U)), "highpass": R(H, fl(H)), "flip_low": R(U, H + fl(L)), "flip_high": R(U, fl(H) + L)}
res = {}
for bm in ["ai_wide", "mk"]:
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 1500, replace=False)); Fv, _ = va.get(sel)
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i), return_raw=True).cpu() for i in range(0, len(Fv), 250)])[:, 0].numpy()
    lo = np.percentile(X, 1, axis=(1, 2), keepdims=True); hi = np.percentile(X, 99, axis=(1, 2), keepdims=True)
    res[f"sim {bm}"] = decomp(np.clip((X - lo) / np.maximum(hi - lo, 1e-3), 0, 1))
rows = json.load(open("out/gbif/all3_shells_s0.json")) + json.load(open("out/gbif/all3_shells_s1.json"))
U = np.stack([crop(r) for r in rows]); D = decomp(U)
summ = {(s["occ"], s["j"]): s["sp"] for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus", "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
sp = np.array([summ[(r[0], r[1])] for r in rows]); grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
for g in ["tent", "spot", "other"]: res[f"real {g}"] = {k: v[grp == g] for k, v in D.items()}
print("set          | " + " | ".join(f"{k:22s}" for k in ["full", "highpass", "flip_low", "flip_high"]))
for nm, d in res.items():
    print(f"{nm:12s} | " + " | ".join(f"{np.median(v):+.2f} ({np.mean(v > 0):.2f}) p {wilcoxon(v).pvalue:.0e}" for v in d.values()))
tab = []
for s in sorted(TENT):
    m = sp == s
    if m.sum() >= 10: tab.append(f"{s} n {m.sum()} full {np.median(D['full'][m]):+.2f} hp {np.median(D['highpass'][m]):+.2f} ({np.mean(D['highpass'][m] > 0):.2f})")
print("tent species:", "; ".join(tab))
