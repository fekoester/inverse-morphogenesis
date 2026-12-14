# Inverse morphogenesis across phylogeny

Do *Conus* species sit close to pattern-forming bifurcations?

This project infers reaction–diffusion parameters from photographs of shells,
using amortised simulation-based inference (neural posterior estimation). The
calibrated posteriors are then fed into phylogenetic comparative methods
(BM/OU, threshold model) across about 300 species.

| activator–inhibitor (prior draws) | activator–substrate (prior draws) |
|---|---|
| ![AI](docs/figures/clean_ai.png) | ![AS](docs/figures/clean_as.png) |

Each panel is a 1-D growing edge (256 cells) recorded over time, top to bottom,
which is how a shell records its pigment pattern.

## What is here

- **Simulator.** Batched GPU/CPU solver for Meinhardt activator–inhibitor and activator–substrate models in dimensionless form, θ = (d, ρ, κ_a, κ_b, κ_s). Diffusion uses the exact DCT propagator, so the stiff Turing regime costs nothing extra. A linear-stability classifier labels each draw as stable, Turing or Hopf.
- **Renderer.** Draws nuisance parameters that turn a clean field into a "photo": crop, rotation, shear, shell bend, pigment curve, colours, lighting, specular highlight, blur, noise. NPE marginalises over all of them.
- **NPE.** A ResNet-18 encoder feeds a conditional rational-quadratic spline flow. Mapping through atanh gives the flow exactly the prior's box support. Only PyTorch is required: no `sbi`, `torchvision` or `matplotlib`.
- **Calibration.** SBC rank histograms, TARP, marginal coverage, R², contraction and posterior correlations (identifiability ridges), each broken down by stability regime.

Details: [docs/model.md](docs/model.md) (maths and numerics),
[docs/running.md](docs/running.md) (how to run),
[docs/literature.md](docs/literature.md) (related work),
[docs/roadmap.md](docs/roadmap.md) (status and next steps).

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
bash scripts/smoke_test.sh        # tiny bank -> NPE -> calibration on CPU, ~4 min
```

## Layout

```
morpho/                 library
  models.py             reaction terms, log-uniform priors, nuisance prior
  simulate.py           batched 1-D growing-edge simulator (Euler reaction + DCT diffusion)
  stability.py          homogeneous steady state, Jacobian, dispersion relation, regime labels
  render.py             nuisance renderer: clean field -> synthetic photo
  encoder.py            ResNet encoder + NPE wrapper
  flows.py              conditional rational-quadratic spline coupling flow
  calibration.py        SBC, TARP, HPD coverage
  bank.py               memory-mapped simulation bank
  pngio.py, plot.py     dependency-free PNG output and raster plots
scripts/                command-line entry points (bank, train, calibrate, preview, ...)
tests/                  unit tests (spline, flow, DCT propagator, stability, growth rates)
docs/                   maths, run instructions, literature, roadmap, figures
```

## Status

Steps 1–3 are done: the literature check, the simulator and the NPE/calibration code.
The simulation banks are being generated, and NPE training waits for GPU time.
See the [roadmap](docs/roadmap.md).
