# Analysis scripts

These are the scripts that produced every number in the paper from the trained networks and the GBIF images.
They are research code, kept **as they were run**. Each one does one step and writes a JSON or NPZ next to itself.
The compact outputs the paper needs are collected in [`../results/`](../results). You do **not** need these scripts
to reproduce the figures: `python paper/make_figures.py` reads only `results/`.

## Layout and how to run them

The scripts call each other through paths of the form `out/<stage>/...`, relative to the repository root.
To re-run them, copy them into place first:

```bash
mkdir -p out && cp -r analysis/gbif analysis/real analysis/mk out/
pip install -e ".[analysis]"
```

Run each script from the repository root, unless its docstring says otherwise. Every script states its arguments in
its first docstring line.

| Stage | Scripts | What they do |
|---|---|---|
| **Data** | `gbif/harvest.py` → `gbif/dl2.py` → `gbif/preprocess2.py` → `gbif/make_shells.py`; `real/fetch_full.py` | Query GBIF for preserved *Conus* specimens with images, download them, keep single-shell photos, cut a body-whorl strip in simulator layout (space × time), and store luminance arrays. 2,346 crops of 454 species. |
| **NPE on real shells** | `real/ctrl_infer*.py`, `mk/ctrl_infer_mk.py`, `gbif/analyse_all3.py`, `mk/analyse_all3_mk.py`, `mk/chain_mk_v3.sh` | Posterior for each crop, plus null controls (phase-randomised, pink noise, row-shuffled, transposed). Information gain, species *F* statistics. |
| **Posterior-predictive checks** | `gbif/ppc*.py`, `mk/ppc_mk.py`, `mk/ppc_compare.py`, `mk/ppc_v1_v3.py` | Draw θ from the posterior, simulate and render, compare 32 image features with the photograph (PIT, posterior/prior distance ratio). |
| **Model choice** | `mk/mc_infer.py`, `mk/mc_report.py`, `mk/mc_knn.py`, `mk/mc_hscale_report.py` | AI-vs-mk classifier, which gives log Bayes factors: calibration on simulations, then real shells. |
| **Time axis / arrow** | `mk/mc_arrow_*.py`, `mk/mc_band*.py`, `mk/mc_v3_alpha.py`, `mk/mc_agree.py`, `mk/v3_check*.py` | Four-class {AI, AI-transposed, mk, mk-transposed} classifier; the tests that ruled out spiral bands, crop aspect and resolution as explanations. |
| **Time reversal** | `mk/mc_reverse.py`, `mk/mc_reverse_ctrl.py`, `mk/mc_reverse_ctrl2.py` | Arrow-of-time statistic *R* = log B(x) − log B(x reversed), with and without smooth lighting gradients. |
| **Early baselines** | `real/spec_npe*.py`, `real/spec_eval.py`, `real/nn_infer.py`, `real/real_infer.py`, `real/train_npe_*.py`, `real/render2.py` | The spectral-summary NPE and the first renderer, which were superseded by the CNN-NPE and `morpho/render.py`. Kept for completeness. |
| **Export** | `export/export_results.py`, `export/export_sim_examples.py` | Collect the compact outputs into `results/` (written for the original working tree; adjust paths at the top). |

The trained networks (`runs/`) and the simulation banks (`bank/`, 10⁵ simulations and ~3 GB per model) are not in the repository. Rebuild them with
`scripts/make_bank.py`, `scripts/train_npe.py` and `scripts/train_model_choice.py`; see
[`../docs/running.md`](../docs/running.md) and the hyperparameter appendix of the paper.

The image downloaders identify themselves to GBIF with a generic research User-Agent. Please keep request rates
low and respect each image's licence. The licence is recorded per image in `results/shells.csv`.
