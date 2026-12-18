"""One-off: collect the compact result files the paper figures need into out/release/repo/results/.
System python, run from the project root."""
import csv, glob, json, os, shutil
import numpy as np

R = os.environ.get("RESULTS", "out/release/repo/results"); os.makedirs(R + "/training", exist_ok=True); os.makedirs(R + "/ppc_examples", exist_ok=True)
TENT = {"textile", "pennaceus", "canonicus", "marmoreus", "omaria", "episcopatus", "aulicus", "ammiralis", "bandanus",
        "milneedwardsi", "gloriamaris", "amadis"}
SPOT = {"eburneus", "pulicarius", "leopardus", "litteratus", "tessulatus", "arenatus", "stercusmuscarum", "betulinus", "byssinus"}
group = lambda s: "tent" if s in TENT else "spot" if s in SPOT else "other"

# ---- media metadata (licence, rights holder) for every shell
meta = {}
for f in ["out/gbif/all3.jsonl", "out/gbif/all3a.jsonl"]:
    for l in open(f):
        r = json.loads(l); meta.setdefault((r["occ"], r["j"]), r)
lic_short = lambda u: ("CC0-1.0" if "zero" in u else "CC-BY-4.0" if "/by/" in u else "CC-BY-NC-4.0" if "by-nc/" in u or "BY-NC 4.0" in u
                       else "CC-BY-NC-ND-4.0" if "by-nc-nd" in u else "CC-BY-NC-SA" if "by-nc-sa" in u else u)
OPEN = {"CC0-1.0", "CC-BY-4.0"}

shells = json.load(open("out/gbif/all3_shells.json"))
mk = {(s["occ"], s["j"]): s for s in json.load(open("out/gbif/all3_summary_mk_v3.json"))["per_shell"]}
mc = json.load(open("out/mk/mc_wide_v3.json")); mcr = {(r["occ"], r["j"]): r for r in mc["real"]}
A = np.load("out/mk/mc_arrow_v3.npz"); names = [str(n) for n in A["names"]]; ix = {n: i for i, n in enumerate(names)}
bar = lambda n: n[:-2] if n.endswith("~T") else n + "~T"


def decomp(z, zT):
    zs = {n: 0.5 * (z[:, ix[n]] + zT[:, ix[bar(n)]]) for n in names}
    lse = lambda a, b: np.logaddexp(a, b)
    return dict(full=zs["mk"] - zs["ai_wide"], sym=lse(zs["mk"], zs["mk~T"]) - lse(zs["ai_wide"], zs["ai_wide~T"]),
                delta=(zs["mk"] - zs["mk~T"]) - (zs["ai_wide"] - zs["ai_wide~T"]),
                orient=lse(zs["ai_wide"], zs["mk"]) - lse(zs["ai_wide~T"], zs["mk~T"]))


Dr = decomp(A["real_z"], A["real_zT"]); ar = {(int(o), int(j)): i for i, (o, j) in enumerate(zip(A["occ"], A["j"]))}
V = np.load("out/mk/mc_reverse_v3.npz"); vr = {(int(o), int(j)): i for i, (o, j) in enumerate(zip(V["occ"], V["j"]))}
ref = json.load(open("out/real/mk_v3_ctrl_full.json")); psd = np.array([r["true"] for r in ref["sim"]]).std(0)
ph = {}
for k in range(2):
    sh = json.load(open(f"out/gbif/all3_shells_s{k}.json")); o = json.load(open(f"out/gbif/mk_v3_all3_s{k}.json"))
    for r, rec in zip(sh, o["cond"]["phase"]): ph[(r[0], r[1])] = round(float(np.sum(np.log(psd / np.array(rec["std"])))), 3)
lg = lambda p: float(np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)))
P = ["d", "rho", "k_a", "k_b", "k_s", "rho_c"]
with open(R + "/shells.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gbif_occurrence", "media_index", "species", "group", "institution", "license", "rights_holder", "ig_mk", "ig_mk_transpose", "ig_mk_phase",
                "p_stable", "p_hopf", "max_re"] + [f"post_mean_log10_{p}" for p in P] +
               ["logit_p_mk", "logit_p_mk_transpose", "logit_p_mk_phase", "logB_full", "logB_sym", "delta_axis", "orientation", "logit_p_mk_reversed"])
    for s in shells:
        k = (s[0], s[1]); m = mk[k]; md = meta.get(k, {}); i = ar[k]; r = mcr[k]
        w.writerow([s[0], s[1], m["sp"], group(m["sp"]), md.get("inst", ""), lic_short(md.get("license", "")), md.get("rights", ""),
                    m["ig"], m["ig_T"], ph[k], m["p"][0], m["p"][2], m["max_re"]] + m["mean"] +
                   [round(lg(r["real"]), 3), round(lg(r["transpose"]), 3), round(lg(r["phase"]), 3)] +
                   [round(float(Dr[q][i]), 3) for q in ["full", "sym", "delta", "orient"]] + [round(float(V["real_rev"][vr[k]]), 3)])
print("shells.csv", len(shells))

# ---- simulation-side results
with open(R + "/sims_model_choice.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["true_model", "p_mk", "regime", "log10_h"])
    for r in mc["sim"]: w.writerow([r["m"], r["p"], r["regime"], r["lh"]])
Ds = decomp(A["sim_z"], A["sim_zT"])
np.savez_compressed(R + "/sims_time_arrow.npz", bank=A["sim_bank"], regime=A["sim_regime"], **{k: v.astype(np.float32) for k, v in Ds.items()})
np.savez_compressed(R + "/sims_reversal.npz", **{k: V[k] for k in V.files if k.startswith(("sim_", "reg_"))})
shutil.copy("runs/mk_v3/calibration.npz", R + "/calibration_mk_v3.npz"); shutil.copy("runs/mk_v3/calibration.json", R + "/calibration_mk_v3.json")
for run in ["mk_v1", "mk_v3", "ai_oe_r2", "mc_wide_v1", "mc_wide_v3", "mc_arrow_v3"]:
    shutil.copy(f"runs/{run}/log.csv", f"{R}/training/{run}.csv")

# ---- posterior-predictive check: per-target summary for v2 / v3 renderer, plus open-licence example images
rs = np.random.RandomState(0)
summ = json.load(open("out/gbif/all3_summary_r2.json"))["per_shell"]
inf = [s for s in summ if s["ig"] > 1.0]; non = [s for s in summ if s["ig"] < 0.19]
inf = [inf[i] for i in rs.permutation(len(inf))[:251]]; non = [non[i] for i in rs.permutation(len(non))[:251]]
tk = [(s["occ"], s["j"]) for s in inf + non] + [None] * 300
pp = {v: json.load(open(f"out/gbif/ppc_mk{'' if v == 'v2' else '_v3'}.json")) for v in ["v2", "v3"]}
assert all(pp["v2"][i]["sp"] == pp["v3"][i]["sp"] for i in range(len(tk)))
pit = {}
with open(R + "/ppc_mk.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["target", "kind", "species", "gbif_occurrence", "d_post_v2", "d_pri_v2", "d_post_v3", "d_pri_v3"])
    for i, k in enumerate(tk):
        a, b = pp["v2"][i], pp["v3"][i]
        w.writerow([i, a["kind"], a["sp"], k[0] if k else "", a["d_post"], a["d_pri"], b["d_post"], b["d_pri"]])
for v in ["v2", "v3"]:
    pit[v] = np.array([r["pit"] if r["pit"] else [np.nan] * 32 for r in pp[v]], dtype=np.float32)
np.savez_compressed(R + "/ppc_mk_pit.npz", kind=np.array([r["kind"] for r in pp["v3"]]), pit_v2=pit["v2"], pit_v3=pit["v3"])
attr = []
for fn in sorted(glob.glob("out/gbif/ppc_mk_v3_img/*.npz")):
    ti = int(os.path.basename(fn)[:4]); k = tk[ti]
    if k is None: continue
    md = meta.get(k, {}); L = lic_short(md.get("license", ""))
    if L not in OPEN: continue
    z = np.load(fn); np.savez_compressed(f"{R}/ppc_examples/{ti:04d}.npz", real=z["real"], pp=z["pp"], d=z["d"])
    attr.append(dict(target=ti, species=str(z["sp"]), kind=str(z["kind"]), gbif_occurrence=k[0], media_index=k[1], license=L,
                     rights_holder=md.get("rights", ""), institution=md.get("inst", "")))
json.dump(attr, open(R + "/ppc_examples/attribution.json", "w"), indent=1)
print("ppc examples with open licence:", len(attr), sorted({a["species"] for a in attr}))
