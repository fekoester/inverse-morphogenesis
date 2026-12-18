"""Figures for the paper and the project page, from the compact files in results/.

    python paper/make_figures.py            # from the repository root; needs numpy, scipy, matplotlib

Writes paper/figures/*.pdf (vector, for LaTeX) and docs/figures/*.png (for the web page).
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import gaussian_kde

R = "results"; PDF = "paper/figures"; PNG = "docs/figures"
os.makedirs(PDF, exist_ok=True); os.makedirs(PNG, exist_ok=True)

# palette (validated categorical slots 1-3) and neutrals
C_AI, C_MK, C_AQ = "#257de0", "#f47230", "#00b894"
C_TENT, C_SPOT, C_OTHER = C_MK, C_AI, "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.family": "DejaVu Sans", "savefig.dpi": 200, "lines.linewidth": 1.5,
                     "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(f"{PDF}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{PNG}/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig); print("saved", name)


def label(ax, s, x=-0.13, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", color=INK)


def img(ax, a, title=None, cmap="gray"):
    ax.imshow(a, cmap=cmap, interpolation="nearest", aspect="auto"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.5)
    if title: ax.set_title(title, fontsize=7.5, color=INK, pad=3)


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        try: out[k] = np.array([float(x) if x != "" else np.nan for x in v])
        except ValueError: out[k] = np.array(v)
    return out


S = read_csv(f"{R}/shells.csv"); G = S["group"]
EX = np.load(f"{R}/sim_examples.npz")
ATTR = {a["target"]: a for a in json.load(open(f"{R}/ppc_examples/attribution.json"))}
ppc_ex = lambda t: np.load(f"{R}/ppc_examples/{t:04d}.npz")
pick = lambda key, i: EX[key][i]
SIMS = {"AI, stable rest state": ("ai_wide_stable", 6), "AI, Turing": ("ai_wide_turing", 6), "AI, Hopf": ("ai_wide_hopf", 4),
        "mk, stable (tents)": ("mk_stable", 9), "mk, Hopf": ("mk_hopf", 6)}
REAL = [(36, "C. textile"), (28, "C. marmoreus"), (180, "C. episcopatus"), (32, "C. eburneus"), (190, "C. pulicarius")]

# ------------------------------------------------------------------ Fig 1: architecture
def fig_architecture():
    fig = plt.figure(figsize=(7.2, 3.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f5f7fa", ec="#9fb3c8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.0, body, ha="center", va="top", fontsize=6.3, color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1, ls="-", c="#5b6b7b", text=None, tx=0, ty=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=c, linestyle=ls))
        if text: ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, ha="center", va="bottom", fontsize=6, color=INK2)

    def thumb(x, y, w, h, a):
        t = fig.add_axes([x / 100, y / 50, w / 100, h / 50]); img(t, a)

    ax.text(1, 48.6, "Training on simulations (amortised, once)", fontsize=8, fontweight="bold", color=INK, va="top")
    ax.text(1, 21.4, "Inference on photographs (one forward pass per shell)", fontsize=8, fontweight="bold", color=INK, va="top")
    # top lane
    box(1, 26, 14, 19, "Prior", "θ ~ log-uniform box\nmodel M ∈ {AI, mk}\n\nsimulator nuisances\nh, Δt_row, noise")
    box(18, 26, 17, 19, "Simulator", "1-D growing edge,\nreaction–diffusion\n∂ₜu = D ∂ₓ²u + f(u; θ)\nIMEX step + exact\nDCT diffusion")
    thumb(37, 30.5, 9, 10, pick("mk_stable_field", 9))
    ax.text(41.5, 29.2, "field (time ↓)", ha="center", fontsize=5.8, color=INK2)
    box(48, 26, 15, 19, "Renderer", "photo nuisances ξ:\ncrop, aspect α, tilt,\nshear, bend, pigment\ncurve, light, blur,\nnoise (v3)")
    thumb(64.5, 30.5, 7, 10, pick("mk_stable_render", 9))
    ax.text(68, 29.2, "image x", ha="center", fontsize=5.8, color=INK2)
    box(73.5, 35, 12, 10, "Encoder", "ResNet-18\nx → h ∈ ℝ¹²⁸", fc="#eef5ff", ec=C_AI)
    box(88, 35.5, 11.5, 9.5, "NPE head", "spline flow\nq_φ(θ | x)", fc="#fff1e9", ec=C_MK)
    box(88, 25, 11.5, 9.5, "Classifier", "p(M | x),\n{AI, AIᵀ, mk, mkᵀ}", fc="#e8f8f3", ec=C_AQ)
    arrow(15.4, 35.5, 17.6, 35.5); arrow(35.4, 35.5, 36.8, 35.5); arrow(46.2, 35.5, 47.6, 35.5); arrow(63.4, 35.5, 64.3, 35.5)
    arrow(71.7, 38.5, 73.1, 39.5); arrow(85.9, 40.0, 87.6, 40.0); arrow(85.9, 37.0, 87.6, 31.0)
    ax.text(79.5, 33.6, "loss: −log q_φ(θ|x)\nor cross-entropy", ha="center", fontsize=5.9, color=INK2, va="top")
    # bottom lane
    box(1, 2, 14, 17, "GBIF photos", "2,346 shells,\n454 Conus species,\nmuseum images\n(CC licences)")
    t = 36
    box(18, 2, 15, 17, "Crop", "detect shell, straighten\ngrowth axis, cut a\nband along the lip,\nresize to 128²")
    thumb(34.5, 5.0, 7, 10, ppc_ex(t)["real"])
    ax.text(38, 3.4, "real x", ha="center", fontsize=5.8, color=INK2)
    box(44, 2, 17, 17, "Same networks", "posterior q_φ(θ | x),\nmodel probability\np(mk | x),\ntime-arrow tests")
    box(64, 2, 17, 17, "Checks", "phase-randomised null,\ntranspose & reversal\ncontrols, posterior-\npredictive check (PPC)")
    pp = ppc_ex(t)["pp"]
    for i in range(3): thumb(82.5 + i * 5.8, 5.0, 5.2, 10, pp[i])
    ax.text(91, 3.4, "PPC draws", ha="center", fontsize=5.8, color=INK2)
    arrow(15.4, 10.5, 17.6, 10.5); arrow(33.4, 10.5, 34.3, 10.5); arrow(41.7, 10.5, 43.6, 10.5); arrow(61.4, 10.5, 63.6, 10.5); arrow(81.4, 10.5, 82.3, 10.5)
    arrow(79.5, 34.8, 55, 19.4, ls="--", c="#9fb3c8", text="trained weights", tx=7, ty=-1)
    save(fig, "fig1_architecture")


# ------------------------------------------------------------------ Fig 2: models, renderer, real crops
def fig_patterns():
    fig, axs = plt.subplots(3, 5, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.32, wspace=0.08, height_ratios=[1, 1, 1]))
    for j, (nm, (key, i)) in enumerate(SIMS.items()):
        img(axs[0, j], pick(f"{key}_field", i), nm); img(axs[1, j], pick(f"{key}_render", i))
    for j, (t, sp) in enumerate(REAL):
        img(axs[2, j], ppc_ex(t)["real"]); axs[2, j].set_title(sp, fontsize=7.5, style="italic", pad=3)
    axs[0, 0].set_ylabel("clean field\n(time ↓, space →)", fontsize=7); axs[1, 0].set_ylabel("rendered (v3)", fontsize=7)
    axs[2, 0].set_ylabel("real crops", fontsize=7)
    for r, l in enumerate("abc"): label(axs[r, 0], l, x=-0.28)
    save(fig, "fig2_patterns")


# ------------------------------------------------------------------ Fig 3: training curves
def fig_training():
    T = lambda r: read_csv(f"{R}/training/{r}.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.38))
    a = axs[0]; m1, m3, ai = T("mk_v1"), T("mk_v3"), T("ai_oe_r2")
    a.plot(m1["step"] / 1e3, m1["val_nll"], "-o", ms=3, color=C_MK, label="mk, renderer v2")
    a.plot((m3["step"] + m1["step"][-1]) / 1e3, m3["val_nll"], "-o", ms=3, color=C_MK, alpha=0.55, label="mk, fine-tuned with v3")
    a.plot(m1["step"] / 1e3, m1["train_nll"], ":", color=C_MK, lw=1)
    a.plot(ai["step"] / 1e3, ai["val_nll"], "-o", ms=3, color=C_AI, label="AI, renderer v2")
    a.set_xlabel("training step (×10³)"); a.set_ylabel("validation NLL  −log q(θ|x)  [nats]"); a.set_title("NPE"); a.legend(loc="upper right")
    label(a, "a", x=-0.3)
    for k, (key, yl) in enumerate([("val_ce", "validation cross-entropy [nats]"), ("val_acc", "validation accuracy")]):
        a = axs[k + 1]; w1, w3, ar = T("mc_wide_v1"), T("mc_wide_v3"), T("mc_arrow_v3")
        a.plot(w1["step"] / 1e3, w1[key], "-o", ms=3, color=C_AQ, label="AI vs mk, v2")
        a.plot((w3["step"] + w1["step"][-1]) / 1e3, w3[key], "-o", ms=3, color=C_AQ, alpha=0.55, label="AI vs mk, fine-tuned v3")
        a.plot(ar["step"] / 1e3, ar[key], "-s", ms=3, color="#6a4ce2", label="4-class time arrow, v3")
        if key == "val_ce": a.axhline(np.log(2), color=INK2, lw=0.8, ls="--"); a.text(0.3, np.log(2) - 0.03, "chance (2-class)", fontsize=6, color=INK2, va="top")
        a.set_xlabel("training step (×10³)"); a.set_ylabel(yl); a.set_title("classifiers")
        label(a, "bc"[k], x=-0.3)
    axs[1].legend(loc="center right", fontsize=6)
    save(fig, "fig3_training")


# ------------------------------------------------------------------ Fig 4: calibration on held-out simulations
def fig_calibration():
    cal = np.load(f"{R}/calibration_mk_v3.npz"); J = json.load(open(f"{R}/calibration_mk_v3.json"))
    lo = np.array([-3.0, -2.0, -5.0, -2.0, -1.5, -1.5]); hi = np.array([1.0, 0.0, -1.0, 0.0, 0.5, 0.5])
    phys = lambda z: lo + (z + 1) * (hi - lo) / 2
    zt, zm, zs, reg = cal["z_true"], cal["z_mean"], cal["z_std"], cal["regime"]
    tt, mm, ss = phys(zt), phys(zm), zs * (hi - lo) / 2
    names = ["log₁₀ d", "log₁₀ ρ", "log₁₀ κ_a", "log₁₀ κ_b", "log₁₀ κ_s", "log₁₀ ρ_c"]
    r2 = J["recovery_all"]["r2"]
    fig = plt.figure(figsize=(7.2, 4.6)); gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.5)
    rng = np.random.RandomState(0); sub = rng.choice(len(zt), 250, replace=False)
    for i in range(6):
        a = fig.add_subplot(gs[i // 3, i % 3])
        for r, c, nm in [(0, C_AQ, "true regime: stable rest state"), (2, "#6a4ce2", "true regime: Hopf (oscillatory)")]:
            m = sub[reg[sub] == r]
            a.errorbar(tt[m, i], mm[m, i], yerr=ss[m, i], fmt="o", ms=2.2, color=c, ecolor=c, elinewidth=0.4, alpha=0.6, label=nm)
        a.plot([lo[i], hi[i]], [lo[i], hi[i]], color=INK2, lw=0.8, ls="--")
        a.set_xlim(lo[i], hi[i]); a.set_ylim(lo[i], hi[i]); a.set_aspect("equal")
        a.set_title(f"{names[i]}   R² = {r2[i]:.2f}"); a.set_xlabel("true value", labelpad=1)
        if i % 3 == 0: a.set_ylabel("posterior mean ± sd", labelpad=1)
        if i == 0:
            label(a, "a", x=-0.35); h, l = a.get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.4, -0.02), fontsize=6.5)
    a = fig.add_subplot(gs[0, 3]); lev = [0.5, 0.68, 0.9, 0.95]
    for i in range(6): a.plot(lev, [J["coverage"][str(l)][i] for l in lev], "-o", ms=2.5, lw=1, color=plt.cm.Oranges(0.35 + 0.1 * i))
    a.plot([0.45, 1], [0.45, 1], color=INK2, lw=0.8, ls="--"); a.set_xlim(0.45, 1); a.set_ylim(0.45, 1)
    a.set_xlabel("nominal level"); a.set_ylabel("empirical coverage"); a.set_title("marginal coverage"); label(a, "b", x=-0.35)
    a = fig.add_subplot(gs[1, 3]); al, ec = np.array(J["tarp"]["alpha"]), np.array(J["tarp"]["ecp"])
    a.plot(al, ec, color=C_MK, label="mk (v3)")
    try:
        Ja = json.load(open(f"{R}/calibration_ai.json")); a.plot(Ja["tarp"]["alpha"], Ja["tarp"]["ecp"], color=C_AI, label="AI (v2)")
    except FileNotFoundError: pass
    a.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--"); a.set_xlabel("credibility level α"); a.set_ylabel("expected coverage")
    a.set_title("joint calibration (TARP)"); a.legend(loc="upper left"); label(a, "c", x=-0.35)
    save(fig, "fig4_calibration")


# ------------------------------------------------------------------ Fig 5: posterior-predictive examples on real shells
def fig_ppc_examples():
    rows = [(36, "C. textile"), (170, "C. marmoreus"), (180, "C. episcopatus"), (7, "C. canonicus"), (32, "C. eburneus"), (190, "C. pulicarius")]
    fig, axs = plt.subplots(len(rows), 5, figsize=(5.4, 6.6), gridspec_kw=dict(hspace=0.12, wspace=0.05))
    for r, (t, sp) in enumerate(rows):
        z = ppc_ex(t); img(axs[r, 0], z["real"])
        axs[r, 0].set_ylabel(sp, fontsize=7.5, style="italic", rotation=0, ha="right", va="center", labelpad=6)
        for k in range(4): img(axs[r, k + 1], z["pp"][k])
    axs[0, 0].set_title("photo crop", fontsize=7.5); [axs[0, k + 1].set_title(f"draw {k + 1}", fontsize=7.5) for k in range(4)]
    save(fig, "fig5_ppc_examples")


# ------------------------------------------------------------------ Fig 6: what the real shells tell the NPE
def fig_species():
    fig = plt.figure(figsize=(7.4, 2.9)); gs = fig.add_gridspec(1, 3, wspace=0.45, width_ratios=[1, 1.25, 1.0])
    a = fig.add_subplot(gs[0]); bins = np.linspace(-0.6, 4, 47)
    for key, c, nm in [("ig_mk_phase", "#bbbbbb", "phase-randomised (null)"), ("ig_mk_transpose", C_AI, "transposed"), ("ig_mk", C_MK, "real crops")]:
        a.hist(S[key], bins=bins, histtype="stepfilled" if key == "ig_mk_phase" else "step", color=c, lw=1.2, label=nm, density=True)
    thr = np.percentile(S["ig_mk_phase"], 99.5); a.axvline(1.0, color=INK2, ls="--", lw=0.8); a.text(1.07, 0.004, "IG = 1", fontsize=6, color=INK2)
    a.set_xlabel("information gain IG [nats]"); a.set_ylabel("density"); a.set_yscale("log"); a.legend(loc="upper right")
    a.set_title(f"IG > 1: {np.mean(S['ig_mk'] > 1):.0%} real, {np.mean(S['ig_mk_phase'] > 1):.0%} null", loc="right"); label(a, "a", x=-0.3)
    # species means in the (log d, log k_b) plane
    a = fig.add_subplot(gs[1]); sp = S["species"]; X, Y = S["post_mean_log10_d"], S["post_mean_log10_k_b"]
    rows = []
    for s in np.unique(sp):
        m = (sp == s) & (S["ig_mk"] > 1)
        if s == "NA" or m.sum() < 5: continue
        rows.append((s, m.sum(), np.median(X[m]), np.median(Y[m]), X[m].std() / np.sqrt(m.sum()), Y[m].std() / np.sqrt(m.sum()), G[m][0]))
    for s, n, x, y, ex, ey, g in rows:
        c = {"tent": C_TENT, "spot": C_SPOT}.get(g, C_OTHER)
        a.errorbar(x, y, xerr=ex, yerr=ey, fmt="o", ms=2.5 + 0.12 * min(n, 30), color=c, ecolor=c, elinewidth=0.5, alpha=0.9 if g != "other" else 0.5, zorder=3 if g != "other" else 2)
        if g != "other" and n >= 15: a.annotate(s, (x, y), xytext=(3, -6 if s in ("canonicus", "pulicarius") else 2), textcoords="offset points", fontsize=5.8, style="italic", color=INK)
    for g, c in [("tent", C_TENT), ("spot", C_SPOT), ("other", C_OTHER)]: a.plot([], [], "o", color=c, label={"tent": "tent species", "spot": "spotted species", "other": "other species"}[g])
    a.set_xlabel("species median log₁₀ d"); a.set_ylabel("species median log₁₀ κ_b"); a.legend(loc="lower right", fontsize=6)
    a.set_title(f"{len(rows)} species, ≥ 5 informative shells"); label(a, "b", x=-0.25)
    # species F statistics
    a = fig.add_subplot(gs[2]); labs = ["log d", "log ρ", "log κ_a", "log κ_b", "log κ_s", "log ρ_c", "IG"]
    Fr = [11.37, 4.44, 6.22, 8.42, 5.97, 5.13, 10.03]; Ft = [8.97, 4.44, 5.28, 8.29, 5.75, 6.56, 8.81]; Fp = [1.30, 1.10, 1.04, 0.91, 1.26, 0.92, 1.36]
    yy = np.arange(len(labs))[::-1]
    a.scatter(Fr, yy, color=C_MK, s=18, label="real crops", zorder=3); a.scatter(Ft, yy, color=C_AI, s=14, marker="s", label="transposed", zorder=3)
    a.scatter(Fp, yy, color="#999999", s=14, marker="D", label="phase null", zorder=3)
    a.set_yticks(yy); a.set_yticklabels(labs); a.axvline(1, color=INK2, lw=0.8, ls="--"); a.set_xlabel("F (125 species)")
    a.set_title("species ANOVA"); a.legend(loc="lower right", fontsize=6); label(a, "c", x=-0.32)
    save(fig, "fig6_species")


# ------------------------------------------------------------------ Fig 7: model choice and the arrow of time
def kde_line(a, v, c, lab, lo, hi, ls="-", fill=False):
    v = v[np.isfinite(v)]; xs = np.linspace(lo, hi, 300); k = gaussian_kde(v)(xs)
    a.plot(xs, k, color=c, ls=ls, label=lab, lw=1.3)
    if fill: a.fill_between(xs, k, color=c, alpha=0.15, lw=0)


def fig_model_choice():
    M = read_csv(f"{R}/sims_model_choice.csv"); A = np.load(f"{R}/sims_time_arrow.npz"); V = np.load(f"{R}/sims_reversal.npz")
    fig = plt.figure(figsize=(7.4, 5.0)); gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.62)
    y = (M["true_model"] == "mk").astype(float); p = M["p_mk"]
    a = fig.add_subplot(gs[0, 0]); e = np.linspace(0, 1, 11); mid, frac, n = [], [], []
    for l, h in zip(e[:-1], e[1:]):
        m = (p >= l) & (p < h) if h < 1 else (p >= l)
        if m.sum(): mid.append(p[m].mean()); frac.append(y[m].mean()); n.append(m.sum())
    a.plot([0, 1], [0, 1], color=INK2, ls="--", lw=0.8); a.plot(mid, frac, "-o", color=C_AQ, ms=3)
    a.set_xlabel("predicted P(mk | x)"); a.set_ylabel("fraction truly mk"); a.set_title("held-out sims: reliability")
    o = np.argsort(-p); tpr = np.cumsum(y[o]) / y.sum(); fpr = np.cumsum(1 - y[o]) / (1 - y).sum(); auc = np.trapezoid(tpr, fpr)
    ins = a.inset_axes([0.58, 0.1, 0.38, 0.38]); ins.plot(fpr, tpr, color=C_AQ, lw=1); ins.plot([0, 1], [0, 1], color=INK2, lw=0.5, ls="--")
    ins.set_xticks([]); ins.set_yticks([]); ins.set_title(f"ROC, AUC {auc:.3f}", fontsize=5.8, pad=1); ins.grid(False)
    label(a, "a", x=-0.3)
    a = fig.add_subplot(gs[0, 1]); L = S["logit_p_mk"]
    for g, c, nm in [("tent", C_TENT, "tents"), ("spot", C_SPOT, "spots"), ("other", C_OTHER, "other")]:
        kde_line(a, L[G == g], c, f"{nm} (median P {1 / (1 + np.exp(-np.median(L[G == g]))):.2f})", -6, 6, fill=g != "other")
    a.axvspan(-0.12, 0.12, color="#cccccc", lw=0, label="phase null")
    a.set_xlabel("log B_mk:AI = logit P(mk | x)"); a.set_ylabel("density"); a.set_xlim(-6, 6)
    a.set_title("real photos"); a.legend(loc="upper left", fontsize=5.8); label(a, "b", x=-0.3)
    # species dot plot
    a = fig.add_subplot(gs[0, 2]); sp = S["species"]; rows = []
    for s in np.unique(sp):
        m = sp == s
        if s == "NA" or m.sum() < 10 or G[m][0] == "other": continue
        bs = [np.median(np.random.RandomState(i).choice(L[m], m.sum())) for i in range(300)]
        rows.append((s, np.median(L[m]), np.percentile(bs, 2.5), np.percentile(bs, 97.5), G[m][0], m.sum()))
    rows.sort(key=lambda r: r[1])
    for k, (s, md, l, h, g, n) in enumerate(rows):
        c = C_TENT if g == "tent" else C_SPOT
        a.plot([l, h], [k, k], color=c, lw=1); a.plot(md, k, "o", color=c, ms=3.5)
    a.set_yticks(range(len(rows))); a.set_yticklabels([f"{r[0]} ({r[5]})" for r in rows], fontsize=6, style="italic"); a.axvline(0, color=INK2, lw=0.8)
    a.set_xlabel("median log B_mk:AI (95% CI)"); a.set_title("tent vs spotted species"); a.grid(axis="y", visible=False)
    label(a, "c", x=-0.75)
    # time-arrow Delta
    a = fig.add_subplot(gs[1, 0]); d = A["delta"]; b = A["bank"]
    kde_line(a, d[b == "ai_wide"], C_AI, "AI sims", -10, 8, ls="--"); kde_line(a, d[b == "mk"], C_MK, "mk sims", -10, 8, ls="--")
    for g, c, nm in [("tent", C_TENT, "real tents"), ("spot", C_SPOT, "real spots")]: kde_line(a, S["delta_axis"][G == g], c, nm, -10, 8, fill=True)
    a.axvline(0, color=INK2, lw=0.8); a.set_xlabel("Δ = log B(x) − log B(xᵀ)"); a.set_ylabel("density"); a.set_title("time-axis evidence")
    a.legend(loc="upper left", fontsize=5.8); label(a, "d", x=-0.3)
    # aspect invariance (numbers from analysis/model_choice/mc_v3_alpha.py)
    a = fig.add_subplot(gs[1, 1]); al = [1.0, 2.0, 3.8, 7.1]
    a.plot(al, [-4.83, -4.96, -4.88, -4.67], "-o", ms=3, color=C_AI, label="AI sims, median Δ")
    a.plot(al, [2.59, 2.64, 2.52, 2.03], "-o", ms=3, color=C_MK, label="mk sims, median Δ")
    a.axvspan(3.15, 4.66, color="#dddddd", alpha=0.6, lw=0); a.text(3.9, 0.3, "real crops\n(10–90%)", fontsize=5.8, ha="center", color=INK2)
    a.set_xscale("log"); a.set_xticks(al); a.set_xticklabels(["1", "2", "3.8", "7.1"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.axhline(0, color=INK2, lw=0.8)
    a.set_xlabel("crop aspect α (space squeeze)"); a.set_ylabel("median Δ"); a.set_title("aspect invariance (sims)"); a.legend(loc="center right", fontsize=5.8)
    label(a, "e", x=-0.3)
    # reversal test (high-pass numbers from analysis/model_choice/mc_reverse_ctrl2.py)
    a = fig.add_subplot(gs[1, 2])
    labs = ["mk sims", "AI sims", "real: other", "real: tents", "real: spots", "C. pennaceus", "C. episcopatus", "C. marmoreus", "C. canonicus", "C. omaria", "C. textile"]
    full = [1.46, -0.21, 0.24, 0.17, 0.07, 1.76, 0.95, 1.14, -0.12, -0.33, -0.05]; hp = [1.35, -0.30, 0.05, 0.13, 0.03, 1.86, 0.97, 0.61, -0.02, -0.04, -0.34]
    yy = np.arange(len(labs))[::-1]
    a.scatter(full, yy, s=14, facecolors="none", edgecolors=INK2, label="full crop", zorder=3)
    a.scatter(hp, yy, s=16, color=[C_MK, C_AI, C_OTHER, C_TENT, C_SPOT] + [C_TENT] * 6, label="pattern only\n(high-pass)", zorder=3)
    a.set_yticks(yy); a.set_yticklabels(labs, fontsize=6); a.axvline(0, color=INK2, lw=0.8); a.axhline(5.5, color=GRID, lw=0.8)
    a.set_xlabel("R = log B(x) − log B(x_rev)"); a.set_title("arrow of time (medians)"); a.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=5.6)
    label(a, "f", x=-0.55)
    save(fig, "fig7_model_choice")


# ------------------------------------------------------------------ Fig 8: posterior-predictive calibration per feature
def fig_ppc_pit():
    P = np.load(f"{R}/ppc_mk_pit.npz"); kind = P["kind"]
    names = [f"r{i}a{j}" for i in range(8) for j in range(3)] + ["q10", "q25", "q50", "q75", "q90", "mid", "edge", "low"]
    ext = lambda X: np.nanmean((X < 0.05) | (X > 0.95), 0)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.25, width_ratios=[2.3, 1]))
    a = axs[0]; xi = np.arange(32)
    for v, c, mk in [("v2", "#bbbbbb", "o"), ("v3", C_MK, "o")]:
        e = ext(P[f"pit_{v}"][kind == "inf"]); a.plot(xi, e, mk, ms=3.5, color=c, label=f"real, renderer {v}")
    a.plot(xi, ext(P["pit_v3"][kind == "sim"]), "_", ms=6, color=C_AI, label="held-out sims (v3)")
    a.axhline(0.10, color=INK2, lw=0.8, ls="--"); a.set_xticks(xi); a.set_xticklabels(names, rotation=90, fontsize=5.6)
    for i in range(8): a.axvspan(3 * i + 1.5, 3 * i + 2.5, color="#fff1e9", lw=0, zorder=0)
    a.set_ylabel("extreme-PIT fraction"); a.set_title("per-feature PPC calibration (nominal 0.10; shaded = time-axis bands)")
    a.legend(loc="upper right", fontsize=6); label(a, "a", x=-0.08, y=1.06)
    a = axs[1]; ppc = read_csv(f"{R}/ppc_mk.csv")
    for kd, c, nm in [("inf", C_MK, "informative real"), ("non", C_OTHER, "uninformative real"), ("sim", C_AI, "held-out sims")]:
        m = ppc["kind"] == kd; r = ppc["d_post_v3"][m] / ppc["d_pri_v3"][m]
        kde_line(a, np.log(r), c, f"{nm}: {np.mean(r < 1):.0%} < 1", -1.5, 1.0)
    a.axvline(0, color=INK2, lw=0.8); a.set_xlabel("log (d_posterior / d_prior)"); a.set_ylabel("density"); a.set_title("posterior vs prior predictive")
    a.legend(loc="upper left", fontsize=5.8); label(a, "b", x=-0.25)
    save(fig, "fig8_ppc_pit")


if __name__ == "__main__":
    fig_architecture(); fig_patterns(); fig_training(); fig_calibration(); fig_ppc_examples(); fig_species(); fig_model_choice(); fig_ppc_pit()
