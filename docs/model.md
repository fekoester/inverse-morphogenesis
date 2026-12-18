# Model, numerics and inference

The maths behind `morpho/`. See [roadmap.md](roadmap.md) for what is planned and
[literature.md](literature.md) for the related work.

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
- Lie splitting: a reaction step, then the exact diffusion propagator exp(Δt·D·L_h) in DCT space. The DCT is an rFFT of the even extension; the eigenvalues are (2−2cos(πj/N))/h². Diffusion puts no limit on the step size, so large d (the Turing regime) is cheap. The step limit is Δt ≤ 0.1/max(1, ρ).
- The reaction step is linearly implicit (first-order Patankar-type IMEX, `react_step` in `morpho/models.py`). Every loss term is linear in the species it removes, so it is treated implicitly; production terms are explicit. For AS, with P(A) = A²/(1+κ_sA²) + κ_a:
  $$B^{n+1} = \frac{B^n + \Delta t\,\kappa_b}{1 + \Delta t\,(\sigma P(A^n) + \rho)},\qquad A^{n+1} = \frac{A^n + \Delta t\,\sigma P(A^n) B^{n+1}}{1 + \Delta t}.$$
  The update stays positive and the loss terms are stable for any Δt.
- **Why it is implicit.** With explicit Euler, about 23% of the first AS bank were artifacts. These were draws with a large consumption rate σP(A*), where Δt·|λ(J₀)| > 2. There, a linearly stable HSS turned into cell-wise period-2 flips that passed the pattern test. Of the stable-regime AS draws accepted at Δt, 59% were no longer patterned at Δt/8. The AI bank was not affected: Δt·|λ| < 1 for every sample, and only 2.3% of accept decisions flipped at Δt/8, all borderline scores. Run `scripts/check_convergence.py` after changing the numerics, and `scripts/check_stable_patterns.py` to examine stable-HSS patterns.
- A batch shares a sub-step count, so `make_bank.py` sorts prior draws by stiffness before batching.
- Linear stability (`morpho/stability.py`): the HSS by bracketed bisection (multiple roots are flagged), the Jacobian by autograd, the dispersion relation λ(k) of J(k) = J₀ − k²diag(1, d), and the analytic Turing test (tr J₀ < 0, det J₀ > 0, det_min = det J₀ − (d f_A + g_B)²/(4d) < 0). Regimes: 0 stable, 1 Turing, 2 Hopf (k = 0), 3 other.

Unit tests (`tests/test_core.py`):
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

Patterned prior draws (clean field, rows = time running downwards, 128 × 256
cells shown at half resolution). These are what goes into the bank:

| activator–inhibitor | activator–substrate |
|---|---|
| ![AI](figures/clean_ai.png) | ![AS](figures/clean_as.png) |

The same fields after the nuisance renderer (crop, rotation, shear, bend,
pigment curve, lighting, blur, noise). This is what the encoder sees in training:

![rendered AI](figures/rendered_ai.png)
![rendered AS](figures/rendered_as.png)

Regenerate with `python scripts/make_figures.py`.

## NPE

- Encoder: ResNet-18 layout, 1 channel, 128×128, about 11M parameters, giving a 128-d context.
- Flow: conditional rational-quadratic spline coupling flow (8 layers, 8 bins; Durkan et al. 2019), implemented in `morpho/flows.py`.
- Support: θ_unit = to_unit(log₁₀θ) ∈ (−1, 1)⁵, then y = atanh(θ_unit), so the posterior has exactly the prior's support. log q(z|x) = log q_flow(y|x) − Σ log(1 − z²).
- Loss: −E log q(z(θ) | render(x, ξ)). The render is re-drawn every batch.
- Calibration (`eval_calibration.py`): SBC rank histograms, TARP expected coverage (joint), marginal coverage at 50/68/90/95%, R² of the posterior mean, contraction 1 − Var_post/Var_prior, all broken down by linear-stability regime.
