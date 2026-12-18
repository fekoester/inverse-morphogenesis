"""Control: is Delta<0 on real shells explained by their weak anisotropy? Bin by orientation logit."""
import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
exec(open("out/mk/mc_arrow_report.py").read().split("print(f\"run step")[0])
S = decomp(D["sim_z"], D["sim_zT"]); bank = D["sim_bank"]; R = decomp(D["real_z"], D["real_zT"])
edges = [-50, 1, 2, 3, 4, 6, 8, 12, 50]
print("orientation-logit bin | real n, med Delta | ai sims n, med Delta | mk sims n, med Delta, frac>0 | mk sims med sym")
for lo, hi in zip(edges[:-1], edges[1:]):
    r = (R["orient"] >= lo) & (R["orient"] < hi)
    out = f"[{lo:>4},{hi:>3}) | {r.sum():4d} {np.median(R['delta'][r]) if r.any() else np.nan:+6.2f} |"
    for b in ["ai_wide", "mk"]:
        s = (bank == b) & (S["orient"] >= lo) & (S["orient"] < hi)
        out += f" {s.sum():4d} {np.median(S['delta'][s]) if s.sum() > 5 else np.nan:+6.2f}"
        if b == "mk": out += f" {np.mean(S['delta'][s] > 0) if s.sum() > 5 else np.nan:.2f} {np.median(S['sym'][s]) if s.sum() > 5 else np.nan:+5.2f}"
        out += " |"
    print(out)
# texture-matched: sims with |sym| < 1
for b in ["ai_wide", "mk"]:
    s = (bank == b) & (np.abs(S["sym"]) < 1)
    print(f"texture-ambiguous sims {b}: n {s.sum()}  med Delta {np.median(S['delta'][s]):+.2f}  frac>0 {np.mean(S['delta'][s] > 0):.2f}")
r = np.abs(R["sym"]) < 1
print(f"texture-ambiguous real: n {r.sum()}  med Delta {np.median(R['delta'][r]):+.2f}  frac>0 {np.mean(R['delta'][r] > 0):.2f}")
# real: orientation strength by group
for g, sp in [("tent", TENT), ("spot", SPOT)]:
    m = np.isin(np.array([str(s) for s in D["real_species"]]) if "real_species" in D.files else np.zeros(0), list(sp))
