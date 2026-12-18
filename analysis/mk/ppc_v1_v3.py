"""Paired PPC comparison: mk NPE with renderer v2 (ppc_mk.json) vs renderer v3 (ppc_mk_v3.json); same targets.
Per-feature PIT: fraction of targets with PIT < 0.05 or > 0.95 (nominal 0.10). System python, run from out/gbif."""
import json, numpy as np
from scipy.stats import wilcoxon
A = json.load(open("ppc_mk.json")); B = json.load(open("ppc_mk_v3.json")); assert len(A) == len(B)
assert all(a["kind"] == b["kind"] and a["sp"] == b["sp"] for a, b in zip(A, B)), "targets differ"
names = [f"r{i}a{j}" for i in range(8) for j in range(3)] + ["q10", "q25", "q50", "q75", "q90", "mid", "edge", "low"]
print("kind | n | median d_post v2 -> v3 | median d_post/d_pri v2 -> v3 | frac d_post<d_pri v2 -> v3 | paired Wilcoxon p (d_post)")
for k in ["inf", "non", "sim"]:
    ok = [i for i in range(len(A)) if A[i]["kind"] == k and A[i]["d_post"] is not None and B[i]["d_post"] is not None]
    a = np.array([A[i]["d_post"] for i in ok]); b = np.array([B[i]["d_post"] for i in ok])
    ra = a / np.array([A[i]["d_pri"] for i in ok]); rb = b / np.array([B[i]["d_pri"] for i in ok])
    print(f"{k:4s} | {len(ok)} | {np.median(a):.2f} -> {np.median(b):.2f} | {np.median(ra):.2f} -> {np.median(rb):.2f} | {np.mean(ra < 1):.2f} -> {np.mean(rb < 1):.2f} | p {wilcoxon(a - b).pvalue:.1g}")
for k in ["inf", "sim"]:
    PA = np.array([A[i]["pit"] for i in range(len(A)) if A[i]["kind"] == k and A[i]["pit"] and B[i]["pit"]])
    PB = np.array([B[i]["pit"] for i in range(len(B)) if B[i]["kind"] == k and A[i]["pit"] and B[i]["pit"]])
    ea = ((PA < .05) | (PA > .95)).mean(0); eb = ((PB < .05) | (PB > .95)).mean(0)
    print(f"\n[{k}] mean extreme-PIT fraction over 32 features: v2 {ea.mean():.2f}  v3 {eb.mean():.2f}  (nominal 0.10)")
    o = np.argsort(-ea)[:10]
    print("  worst v2 features: " + ", ".join(f"{names[i]} {ea[i]:.2f}->{eb[i]:.2f} (meanPIT {PA[:, i].mean():.2f}->{PB[:, i].mean():.2f})" for i in o))
    t = [names.index(f"r{i}a2") for i in range(4, 8)]; s = [names.index(f"r{i}a0") for i in range(4, 8)]
    print(f"  fine-scale time-axis bands r4-7 a2: extreme {ea[t].mean():.2f} -> {eb[t].mean():.2f}, mean PIT {PA[:, t].mean():.2f} -> {PB[:, t].mean():.2f}")
    print(f"  fine-scale space-axis bands r4-7 a0: extreme {ea[s].mean():.2f} -> {eb[s].mean():.2f}, mean PIT {PA[:, s].mean():.2f} -> {PB[:, s].mean():.2f}")
