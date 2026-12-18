"""Control for mc_reverse: is R>0 on real shells caused by smooth gradients (lighting, shell taper) along time?
High-pass the crops (subtract Gaussian sigma 12 px) and also flip only the low-pass part. argv: RUN_DIR"""
import json, os, sys
import numpy as np, torch
from scipy import ndimage as ndi
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk")); sys.path.insert(0, os.path.join(ROOT, "out", "mk", "scripts"))
src = open("out/mk/mc_arrow_infer.py").read(); exec(src[:src.index("out = {")]); exec(src[src.index("def finish"):src.index("def phase_rand")])
iM = names.index("mk"); iA = names.index("ai_wide"); lg = lambda z: z[:, iM] - z[:, iA]
rows = json.load(open("out/gbif/all3_shells_s0.json")) + json.load(open("out/gbif/all3_shells_s1.json"))
U = np.stack([crop(r) for r in rows]); L = np.stack([ndi.gaussian_filter(u, 12) for u in U]); H = U - L
S = lambda A: standardize(torch.from_numpy(np.ascontiguousarray(A).astype(np.float32))[:, None])
fl = lambda A: A[:, ::-1]
R = lambda A, B: lg(logp(S(A))) - lg(logp(S(B)))
res = {"full flip": R(U, fl(U)), "high-pass only, flipped": R(H, fl(H)), "flip low-pass only (high-pass kept)": R(U, H + fl(L)),
       "flip high-pass only (low-pass kept)": R(U, fl(H) + L)}
summ = {(s["occ"], s["j"]): s["sp"] for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus", "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
sp = np.array([summ[(r[0], r[1])] for r in rows]); grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
for k, d in res.items():
    print(f"{k:38s} | " + " | ".join(f"{g} R {np.median(d[grp == g]):+.2f} ({np.mean(d[grp == g] > 0):.2f})" for g in ["tent", "spot", "other"]))
lp = np.array([np.corrcoef(np.arange(128), l.mean(1))[0, 1] for l in L])
print(f"low-pass time gradient corr(row, mean intensity): median {np.median(lp):+.2f}; Spearman(R_full, gradient) {__import__('scipy.stats', fromlist=['x']).spearmanr(res['full flip'], lp)[0]:+.2f}")
