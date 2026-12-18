# Inverse morphogenesis: reading reaction–diffusion parameters off cone-snail shells

**How much of the mechanism behind a shell pattern can a neural network recover from a single museum photograph?**

[**Paper (PDF)**](paper/main.pdf) · [**Project page**](https://fekoester.github.io/inverse-morphogenesis/) · [Maths & numerics](docs/model.md) · [How to run](docs/running.md)

![Pipeline](docs/figures/fig1_architecture.png)

Cone snails (*Conus*) lay down their pigment one thin line at a time, along the growing edge of the shell.
The shell is therefore a space–time diagram of a one-dimensional pattern-forming system. Hans Meinhardt showed in
the 1980s that simple reaction–diffusion models reproduce stripes, spots, travelling waves and the famous "tent"
triangles of *Conus textile*. This project runs that idea **backwards**. It starts from 2,346 photographs of 454
species from natural-history collections and asks which model parameters, and which model, produced each pattern.

## The short version

| | |
|---|---|
| ✅ **Calibrated inference works on simulations.** | Posteriors pass simulation-based calibration (TARP deviation ≤ 0.034; 90 % intervals cover 89–91 %). |
| ✅ **Photos carry real species information.** | A quarter of the shells give informative posteriors, against none of the phase-randomised controls. Posterior means separate species (F up to 11.4, against ≈ 1 for nulls), and they survive a change of observation model (Spearman 0.91–0.97). |
| ⚠️ **A striking result turned out to be an artefact.** | "*Conus* sits just past a Hopf bifurcation" was the network's default answer for images it could not place. Training with null images (outlier exposure) made it disappear. |
| ⚠️ **Mechanism choice sits at the systematic floor.** | Tent species lean towards the three-component Meinhardt–Klingler model, spotted species towards the two-component model. But two classifiers, each calibrated on simulations, disagree by ≈ 0.6 nats on real tents, about the size of the signal. |
| ⚠️ **The arrow of time is mostly missing.** | Simulated mk dynamics leave a clear time-asymmetric fingerprint. In photographs it largely disappears once lighting gradients are removed. *C. pennaceus* and *C. episcopatus* are the exceptions. |

**Bottom line:** single photographs reliably constrain *coarse pattern statistics*. Deciding between *mechanisms*
requires closing a sim-to-real gap that standard simulation-based calibration cannot see. The paper spells out
every check that led there.

## How it works

**1. Simulate.** Two mechanisms on a dimensionless 1-D growing edge (256 cells × 128 time rows):

* **AI**, activator–inhibitor with saturation, θ = (d, ρ, κ<sub>a</sub>, κ<sub>b</sub>, κ<sub>s</sub>):

  $$\partial_t A = \sigma\,\frac{A^2/B + \kappa_a}{1+\kappa_s A^2} - A + \partial_x^2 A,\qquad
    \partial_t B = \rho\,(\sigma A^2 - B) + \kappa_b + d\,\partial_x^2 B$$

* **mk**, Meinhardt–Klingler: a global hormone *C*, produced by active cells, sets the inhibitor lifetime.
  This is the classical mechanism for tents. θ gains ρ<sub>c</sub>:

  $$\partial_t A = \frac{\sigma A^2}{(1+\kappa_s A^2)(\kappa_b+B)} + \kappa_a - A + \partial_x^2 A,\quad
    \partial_t B = \frac{\sigma A^2}{1+\kappa_s A^2} - \frac{\rho}{C}B + d\,\partial_x^2 B,\quad
    \dot C = \rho_c(\langle A\rangle_x - C)$$

Here d = D<sub>b</sub>/D<sub>a</sub>, ρ = r<sub>b</sub>/r<sub>a</sub>, and σ(x) = 1 + δη(x) is frozen cell-to-cell noise.

Diffusion with no-flux ends is propagated exactly in the cosine (DCT-II) basis,
$\hat u_j \leftarrow e^{-D\lambda_j \Delta t}\hat u_j$ with $\lambda_j = (2-2\cos(\pi j/N))/h^2$, so stiff
Turing-regime parameters cost nothing extra. A linear-stability analysis labels every draw as stable, Turing or Hopf.

**2. Render.** Real crops are not clean fields. A stochastic renderer draws nuisances: crop and **aspect ratio**,
rotation, shear, shell curvature, pigment response, colours, lighting gradients, specular highlights, blur and noise.
It turns each field into a synthetic photograph. The network has to marginalise over all of them.

![Patterns](docs/figures/fig2_patterns.png)

**3. Learn the posterior.** A ResNet-18 encoder maps a photo *x* to a 128-dim context. A conditional
rational-quadratic spline flow (8 layers) on atanh-mapped parameters gives $q_\phi(\theta\mid x)$ with the prior's
exact box support. Training minimises the forward KL, i.e. maximises
$\mathbb E_{p(\theta)p(x\mid\theta)}\log q_\phi(\theta\mid x)$ over simulated pairs. A further 15 % of each batch are
**null images** (phase-randomised or power-law noise) whose target is the prior. This teaches the network to say
"I don't know".

**4. Compare models.** A classifier trained on balanced simulations from both models returns the log Bayes factor
directly as its logit: $\log B_{\rm mk:AI}(x) = \operatorname{logit} p(\text{mk}\mid x)$. A four-class variant
{AI, AI<sup>T</sup>, mk, mk<sup>T</sup>} tests which image axis is time. Comparing *x* with its time-reversed copy
gives an arrow-of-time statistic $R = \log B(x) - \log B(x_{\rm rev})$.

**5. Check everything against controls.** Every real-data number is compared with phase-randomised nulls,
transposed and reversed images, and posterior-predictive simulations.

## Results in pictures

| Training curves | Calibration on held-out simulations |
|---|---|
| ![training](docs/figures/fig3_training.png) | ![calibration](docs/figures/fig4_calibration.png) |

**What the network learns from real shells.** Information gain separates real crops from nulls, and species
cluster in parameter space:

![species](docs/figures/fig6_species.png)

**Posterior-predictive draws.** Each row pairs a real shell (left) with simulations from its posterior. The draws
match scale, orientation and line density, but rarely the pattern itself:

<p align="center"><img src="docs/figures/fig5_ppc_examples.png" width="70%"></p>

**Model choice and the arrow of time:**

![model choice](docs/figures/fig7_model_choice.png)

## Repository layout

```
morpho/            the library: simulator, stability analysis, renderer, encoder, spline flow, calibration
scripts/           entry points: build a simulation bank, train NPE / classifiers, evaluate calibration
analysis/          the scripts that produced the paper's real-data numbers (see analysis/README.md)
results/           compact outputs (per-shell table, calibration, training logs, examples): 9 MB
paper/             main.tex, main.pdf, refs.bib and make_figures.py (results/ -> figures)
docs/              maths, run instructions, literature notes, project page and figures
tests/             unit tests (spline flow, DCT propagator, stability, growth rates)
```

## Quickstart

```bash
pip install -e ".[dev,analysis]"
pytest -q                                   # unit tests
python paper/make_figures.py                # rebuild every figure from results/
bash scripts/smoke_test.sh                  # tiny bank -> NPE -> calibration on CPU, ~4 min
```

The full pipeline (100k-sample banks, GPU training, inference on 2,346 shells) is described in
[docs/running.md](docs/running.md) and [analysis/README.md](analysis/README.md). The only hard dependencies are
PyTorch and NumPy. The flow, the encoder and the PNG output are self-contained.

`results/shells.csv` is the main per-shell table: GBIF occurrence, species, licence, information gain, posterior
means, stability probabilities, Bayes factors and time-axis statistics for all 2,346 crops. It is a good starting
point for your own analysis.

## Citing

```bibtex
@misc{koester2026conus,
  author = {Köster, Felix},
  title  = {Inverse morphogenesis: amortised inference of reaction--diffusion mechanisms from cone-snail shell photographs},
  year   = {2026},
  howpublished = {\url{https://github.com/fekoester/inverse-morphogenesis}}
}
```

## Licences and data

* **Code**: [MIT](LICENSE).
* **Paper, figures, derived tables**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* **Shell photographs** come from museum collections via [GBIF](https://www.gbif.org) and keep their own licences.
  Only CC BY and CC0 images are reproduced here, with per-image attribution in the paper's appendix,
  `results/ppc_examples/attribution.json` and `results/shells.csv`. Raw images are not redistributed: the
  downloader scripts fetch them from GBIF.

We thank the natural-history collections that publish their specimen photographs through GBIF.
