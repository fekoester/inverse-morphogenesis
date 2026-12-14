# Inverse morphogenesis across phylogeny: steps 2–3

Amortised simulation-based inference (NPE) of shell-pattern model parameters
from photographs. This folder covers the simulator, the nuisance renderer, NPE
training and the calibration checks. Plan and literature check: Notion page
"A. Inverse morphogenesis across phylogeny" and its subpage "A · Step 1:
Literature check".

Only dependency: PyTorch (tested with torch 2.13 + ROCm 7.1 and torch 2.15 CPU),
plus numpy and pytest. No torchvision, matplotlib or sbi needed. PNGs are
written by `morpho/pngio.py`.

## Models (dimensionless)

Activator–inhibitor with saturation (Meinhardt), after rescaling
t → r_a t, x → x/√(D_a/r_a), a = ρA, b = (sρ/r_a)B:

$$A_t = \sigma\,\frac{A^2/B + \kappa_a}{1+\kappa_s A^2} - A + A_{xx},\qquad
B_t = \rho(\sigma A^2 - B) + \kappa_b + d\,B_{xx}$$

Activator–substrate depletion:

$$A_t = \sigma B\Big(\frac{A^2}{1+\kappa_s A^2}+\kappa_a\Big) - A + A_{xx},\qquad
B_t = \kappa_b - \sigma B\Big(\frac{A^2}{1+\kappa_s A^2}+\kappa_a\Big) - \rho B + d\,B_{xx}$$

**Targets:** θ = (d, ρ, κ_a, κ_b, κ_s), log-uniform priors (`morpho/models.py`).
**Nuisance ξ** (marginalised by NPE, never inferred):
- grid spacing h in units of √(D_a/r_a): pattern wavelength in pixels, since the photo scale is unknown;
- time per image row: the growth rate;
- frozen source-density noise σ(x) = 1 + δη(x) (Meinhardt's cell-to-cell fluctuations);
- the initial condition;
- everything in the renderer: crop, rotation, shear, shell bend, pigment threshold or gain or gamma, colours, lighting, specular highlight, blur, noise, flips.

### Identifiability

Absolute time, length and amplitude scales are removed analytically. That
leaves the 5 dimensionless groups above. The amplitude of A is also removed
in the bank (99th-percentile normalisation), because the pigment transfer is
unknown. Hishinuma et al. 2025 found posterior ridges along constant k_max.
`eval_calibration.py` reports the median posterior correlation matrix so
such ridges are visible, and the next step is to reparametrise along them.

### Prior conditioning

Photos only show patterned shells. The bank therefore keeps only runs whose
std/mean of A over the second half of the run exceeds `--pattern-thr`
(default 0.05). The effective prior is p(θ | patterned). Every draw,
accepted or not, is logged with its linear-stability regime (`meta['all']`),
so the acceptance map over the full box is available for the bifurcation
analysis.

## Numerics

- The growing edge has N = 256 cells with no-flux ends. Rows are successive times (64 burn-in rows, then 128 recorded rows).
- Lie splitting: an explicit Euler reaction step, then the exact diffusion propagator exp(Δt·D·L_h) in DCT space. The DCT is an rFFT of the even extension; the eigenvalues are (2−2cos(πj/N))/h². Diffusion puts no limit on the step size, so large d (the Turing regime) is cheap. The step limit is Δt ≤ 0.1/max(1, ρ).
- A batch shares a sub-step count, so `make_bank.py` sorts prior draws by stiffness before batching.
- Linear stability (`morpho/stability.py`): the HSS by bracketed bisection (multiple roots are flagged), the Jacobian by autograd, the dispersion relation λ(k) of J(k) = J₀ − k²diag(1, d), and the analytic Turing test (tr J₀ < 0, det J₀ > 0, det_min = det J₀ − (d f_A + g_B)²/(4d) < 0). Regimes: 0 stable, 1 Turing, 2 Hopf (k = 0), 3 other.

Checks (`tests/`, all passing):
- the spline is exact and its log-determinant matches finite differences;
- the flow is consistent and normalised;
- the DCT propagator equals expm(L);
- the HSS is a fixed point;
- a single Turing mode grows at Re λ(k) from the dispersion relation, to within 10%;
- shapes and finiteness hold end to end.

Prior probe (384 draws per model, CPU):

| | AI | AS |
|---|---|---|
| patterned (acceptance) | 0.34 | 0.18 |
| patterned among linear Turing | 100% | 94% |
| patterned among linear Hopf | 89% | 100% |
| patterned among linearly stable HSS | 5% | 8% |

The stable-but-patterned draws are subcritical, excitable or bistable cases.
They are exactly the ones a linear-stability "distance to the boundary" misses,
so keep an eye on them.

## NPE

- Encoder: ResNet-18 layout, 1 channel, 128×128, about 11M parameters, giving a 128-d context.
- Flow: conditional rational-quadratic spline coupling flow (8 layers, 8 bins; Durkan et al. 2019), implemented in `morpho/flows.py`.
- Support: θ_unit = to_unit(log₁₀θ) ∈ (−1, 1)⁵, then y = atanh(θ_unit), so the posterior has exactly the prior's support. log q(z|x) = log q_flow(y|x) − Σ log(1 − z²).
- Loss: −E log q(z(θ) | render(x, ξ)). The render is re-drawn every batch.
- Calibration (`eval_calibration.py`): SBC rank histograms, TARP expected coverage (joint), marginal coverage at 50/68/90/95%, R² of the posterior mean, contraction 1 − Var_post/Var_prior, all broken down by linear-stability regime.

## Running on einstein (shared RX 7800 XT, ROCm)

```bash
cd ~/projeccts/inverse-morphogenesis
PY=/home/felix/venvs/rocm/bin/python
$PY scripts/gpu_status.py                       # current load
PY=$PY bash scripts/smoke_test.sh               # ~4 min on CPU, no GPU needed
PY=$PY bash scripts/run_pipeline.sh ai          # waits for the GPU, then bank -> train -> calibrate
PY=$PY bash scripts/run_pipeline.sh as
```

`run_pipeline.sh` waits until at least `FREE_GB` (default 6) of VRAM is free
and the GPU is at most `MAX_BUSY` (default 50)% busy. Every job caps itself at
`VRAM_FRAC` (default 0.4) of VRAM with
`torch.cuda.set_per_process_memory_fraction`, so it will not starve the other
training runs. Bank generation and training are resumable (`--resume`), so
they can be stopped and restarted.

The bank can also be generated on CPU now, while the GPU is busy:

```bash
$PY scripts/make_bank.py --model ai --device cpu --batch 512 --draw 4096 --n-accept 200000
```

On CPU this is about 50–150 simulations/s for 4 cores and roughly 4× that on 16 cores. With an acceptance of 0.2–0.35 that is a few hours per model.

Disk: 200k accepted samples is 200k × 128 × 256 bytes ≈ 6.5 GB per model.

## Next

1. The Gong et al. 2012 neurosecretory model as a third simulator (needs the equations from the paper or its SI).
2. Mixed NPE or classifier for model comparison p(M | x).
3. Regime map over the prior box and signed distance to the boundary (linear and empirical).
4. Real data: curation of *Conus* images, unrolling and segmentation, posterior predictive checks, misspecification detection (Schmitt et al. 2023).
