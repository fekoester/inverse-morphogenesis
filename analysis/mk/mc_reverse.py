"""Time-reversal test with the direction-aware 2-class classifier (ai_wide vs mk, p_vflip 0).
R(x) = logit P(mk|x) - logit P(mk|x_rev), x_rev = rows reversed (time runs backwards).
Run from project root with the venv python.  argv: RUN_DIR OUT_NPZ"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
ROOT = os.getcwd(); sys.path.insert(0, os.path.join(ROOT, "out", "mk")); sys.path.insert(0, os.path.join(ROOT, "out", "mk", "scripts"))
src = open("out/mk/mc_arrow_infer.py").read()
pre = src[:src.index("out = {")].replace("names = c[\"model_names\"]; K = len(names)", "names = c[\"model_names\"]; K = len(names)")
exec(pre)  # net, rcfg (v3, p_vflip 0), logp, T, render, Bank, standardize
iM = names.index("mk"); iA = names.index("ai_wide")
lg = lambda z: z[:, iM] - z[:, iA]
flip = lambda X: torch.flip(X, dims=[2])
out = {}
for bm in ["ai_wide", "mk"]:
    nsh = len(Bank("bank", bm).fields); va = Bank("bank", bm, shards=[nsh - 1])
    sel = np.sort(rng.choice(len(va.stab["regime"]), 2000, replace=False)); Fv, _ = va.get(sel)
    X = torch.cat([render(Fv[i:i + 250].to(dev), rcfg, generator=torch.Generator(device=dev).manual_seed(7 + i)).cpu() for i in range(0, len(Fv), 250)])
    out[f"sim_{bm}"] = lg(logp(X)); out[f"sim_{bm}_rev"] = lg(logp(flip(X))); out[f"reg_{bm}"] = va.stab["regime"][sel].numpy()
exec(src[src.index("def finish"):src.index("def phase_rand")])
rows = json.load(open("out/gbif/all3_shells_s0.json")) + json.load(open("out/gbif/all3_shells_s1.json"))
U = np.stack([crop(r) for r in rows]); Xr = standardize(torch.from_numpy(U)[:, None])
out |= dict(real=lg(logp(Xr)), real_rev=lg(logp(flip(Xr))), occ=np.array([r[0] for r in rows]), j=np.array([r[1] for r in rows]))
np.savez_compressed(sys.argv[2], **out)
summ = {(s["occ"], s["j"]): s["sp"] for s in json.load(open("out/gbif/all3_summary_mk.json"))["per_shell"]}
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus", "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
sp = np.array([summ[(int(o), int(j))] for o, j in zip(out["occ"], out["j"])])
grp = np.array(["tent" if s in TENT else "spot" if s in SPOT else "other" for s in sp])
from scipy.stats import wilcoxon
print("group | median logit(x)  logit(x_rev)  R = difference (frac R>0)  Wilcoxon p")
for bm in ["ai_wide", "mk"]:
    a, b = out[f"sim_{bm}"], out[f"sim_{bm}_rev"]; reg = out[f"reg_{bm}"]
    print(f"sim {bm:8s} | {np.median(a):+.2f}  {np.median(b):+.2f}  R {np.median(a - b):+.2f} ({np.mean(a > b):.2f})")
    for r, nm in [(0, "stable"), (2, "Hopf"), (1, "Turing")]:
        m = reg == r
        if m.sum() > 30: print(f"    {nm:7s} n {m.sum():4d} | {np.median(a[m]):+.2f}  {np.median(b[m]):+.2f}  R {np.median(a[m] - b[m]):+.2f} ({np.mean(a[m] > b[m]):.2f})")
a, b = out["real"], out["real_rev"]
for g in ["tent", "spot", "other"]:
    m = grp == g; d = a[m] - b[m]
    print(f"real {g:5s} n {m.sum():4d} | {np.median(a[m]):+.2f}  {np.median(b[m]):+.2f}  R {np.median(d):+.2f} ({np.mean(d > 0):.2f})  p {wilcoxon(d).pvalue:.1g}")
print("species n>=10, by median R:")
tab = []
for s in np.unique(sp):
    m = sp == s
    if m.sum() >= 10 and s != "NA": d = a[m] - b[m]; tab.append((s, m.sum(), np.median(a[m]), np.median(d), np.mean(d > 0)))
tab.sort(key=lambda t: -t[3])
for t in tab[:12] + [("...",)] + tab[-8:]:
    print("   ..." if len(t) == 1 else f"   {t[0]:16s} {t[1]:3d} logit {t[2]:+.2f} R {t[3]:+.2f} ({t[4]:.2f}){' *tent' if t[0] in TENT else ' *spot' if t[0] in SPOT else ''}")
