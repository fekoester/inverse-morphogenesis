# Literature check (step 1)

Condensed from the Notion page "A · Step 1: Literature check" (December 2026).

**Verdict.** Gong et al. (PNAS 2012) did the core idea once, at small
scale: they hand-fitted a mechanistic shell-pattern model to 19 *Conus* species and
ran comparative methods on the fitted parameters. Three things are new here:

- scale (~300 species);
- calibrated amortised inference;
- formal comparison of competing mechanisms.

So is the **bifurcation-proximity question** itself: do species sit near Turing or Hopf boundaries? I found no paper that asks it.

Limits: Hishinuma 2025 was read in full. For Gong 2012, Boettiger 2009 and
Allen 2011 only the abstracts were accessible. The 2026 PRR excitability paper
has **not been read**.

## 1. *Conus* patterns × phylogeny

- **Gong, Matzke, Ermentrout, Song, Vendetti, Slatkin & Oster 2012**, "Evolution of patterns on *Conus* shells", PNAS 109. [doi:10.1073/pnas.1119859109](https://doi.org/10.1073/pnas.1119859109)
  - Neurosecretory mantle model, not reaction–diffusion; some species need a second network.
  - Parameters were tuned by hand per species, with no likelihood or uncertainty.
  - Phylogenetic signal was present, so they used BM ancestral reconstruction and re-simulated ancestors.
  - Some ancestors lie *outside* the range of their descendants. That is what BM in θ pushed through a bifurcating map θ ↦ x would produce. → baseline and motivation; **reproducing their 19 species is a validation milestone**.
- Competing mechanisms for model comparison:
  - Meinhardt activator–inhibitor and substrate-depletion RD, including hormone-like global variants (*The Algorithmic Beauty of Sea Shells*; Fowler, Meinhardt & Prusinkiewicz 1992);
  - the neural model of Boettiger, Ermentrout & Oster 2009, PNAS 106 (about 9 parameters);
  - "Dynamic excitability underlies molluscan shell pigmentation", Phys. Rev. Research 8, 033052 (2026). It argues that fast switching between two dynamical states underlies several pattern classes. **Must read.**

## 2. Inferring pattern-model parameters from images

| Work | Method | Real data | Posterior / calibration | Phylogeny |
|---|---|---|---|---|
| Hishinuma, Takigawa-Imamura & Miura 2025, PLOS CB | frozen CLIP ViT-B/32 → contrastive MLP to 2-D → NGBoost Gaussian; per-image posteriors multiplied | 6 images, used only for model selection | 2 Turing parameters, no SBC; posteriors are ridges along constant k_max | no |
| Schnörr & Schnörr 2021, Mach. Learn. | resistance-distance histograms, Wasserstein kernels, CNN; Gierer–Meinhardt with 4 parameters | no | point estimates | no |
| Matas-Gil & Endres 2023 | least squares and PINNs | one chemical pattern | no | no |
| Kazarnikov et al. 2022 | correlation-integral likelihood plus MCMC | no | MCMC | no |
| Octopus CA–Turing inverse model, PLOS ONE 2021 | CNN regression | octopus skin | no | no |
| TRENDy (Ricci et al. 2024) | equation-free neural ODE; locates Turing and Hopf bifurcations | ocellated lizard | no | no |
| Zebrafish ABM + TDA, 2026 | ABC on topological summaries | model | ABC | no |

**The gap:** no existing work combines amortised NPE with SBC/TARP calibration on real photos across many species and then feeds the posteriors into comparative methods.

Baselines:
- Hishinuma 2025 for the inference module;
- TRENDy for bifurcation localisation.

## 3. Comparative analysis of pattern parameters

- **Allen, Cuthill, Scott-Samuel & Baddeley 2011**, Proc. R. Soc. B, "Why the leopard got its spots". 35 felid species were placed in an RD pattern space by human matching. They found little phylogenetic signal.
- **Miyazawa 2020**, Sci. Adv., "Pattern blending". Labyrinthine *Arothron* are hybrids. → **2-D validation**: a hybrid's posterior should lie between its parents' posteriors.
- Salazar-Ciudad & Jernvall tooth models (2010; sharks 2023). The parameter → phenotype map is degenerate and its transitions are asymmetric.
- Theory: Jaeger & Monk on dynamical-systems evo-devo.

## 4. Phylogeny and data coverage

- Puillandre et al. 2014: **320 of 761** *Conus* species (COI, 16S, 12S).
- Phuong et al. 2019, Syst. Biol.: 314 species by exon capture.
- Expected sample after intersecting with usable images: n ≈ 250–320 tips, about 15× Gong 2012.
- Images:
  - ConoServer, 119-species set;
  - Scientific Data 2019 shell dataset, 7,894 species and 59k images;
  - GBIF/iDigBio media.
  Licences are still open.

## 5. SBI methods to use

- Misspecification detection: Schmitt et al. 2023 ([arXiv:2112.08866](https://arxiv.org/abs/2112.08866)).
- Sim-to-real: self-consistency losses on unlabelled real photos.
- Mixed discrete and continuous NPE for model indicator plus θ ([arXiv:2605.13551](https://arxiv.org/abs/2605.13551)); amortised model comparison ([arXiv:2508.20614](https://arxiv.org/abs/2508.20614)).

## 6. Threshold model

Felsenstein 2012 (`phytools::threshBayes`): the liability is θ and the discrete state is the pattern regime.

$$\theta_{\text{tip}} \sim \mathcal N(\mu,\ \sigma^2 C_{\text{tree}}),\qquad
x_{\text{tip}} = \mathbb 1[\,g(\theta_{\text{tip}}) > 0\,]$$

Here g is the signed distance to the regime boundary. It comes from linear stability where that applies, otherwise from an empirical classifier.

## To read in full

- [ ] Gong et al. 2012: model, parameter list, how fits were judged
- [ ] Boettiger, Ermentrout & Oster 2009: equations
- [ ] PRR 2026 excitability paper
- [x] Hishinuma et al. 2025
- [ ] Allen et al. 2011: pattern-space construction
- [ ] "Cited by" search for Gong 2012 and Hishinuma 2025
