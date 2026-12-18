"""Dimensionless 1D shell-pattern models and their priors.

Every model is written in non-dimensional form, so that only parameters that a
photograph can in principle constrain remain (see README, "Identifiability").

Activator-inhibitor with saturation (Meinhardt, "The Algorithmic Beauty of Sea
Shells"), raw form

    a_t = s (a^2/b + b_a) / (1 + s_a a^2) - r_a a + D_a a_xx
    b_t = s a^2 - r_b b + b_b + D_b b_xx

Rescale t -> r_a t, x -> x / sqrt(D_a/r_a), a = rho A, b = (s rho / r_a) B with
rho = r_b / r_a. This gives

    A_t = sigma (A^2/B + k_a) / (1 + k_s A^2) - A + A_xx
    B_t = rho (sigma A^2 - B) + k_b + d B_xx

with d = D_b/D_a, k_a = s b_a / (r_a rho), k_s = s_a rho^2, k_b = b_b r_a/(s rho^2).
sigma(x) = 1 + delta * eta(x) is Meinhardt's frozen per-cell source-density
fluctuation (a nuisance, not a target).

Activator-substrate depletion, raw form

    a_t = s b (a^2/(1 + s_a a^2) + b_a) - r_a a + D_a a_xx
    b_t = b_b - s b (a^2/(1 + s_a a^2) + b_a) - r_b b + D_b b_xx

With a = alpha A, alpha^2 = r_a/s, b = (r_a/(s alpha)) B this becomes

    A_t = sigma B (A^2/(1 + k_s A^2) + k_a) - A + A_xx
    B_t = k_b - sigma B (A^2/(1 + k_s A^2) + k_a) - rho B + d B_xx

Both models have the same 5 targets theta = (d, rho, k_a, k_b, k_s), sampled
log-uniformly.

Activator-inhibitor with a hormone-controlled inhibitor lifetime ("mk";
Meinhardt & Klingler 1987, J. theor. Biol. 126, the Oliva porphyria model;
checked against a port of Meinhardt's own program), raw form

    a_t = s a^2 / ((1 + s_a a^2)(s_b + b)) + b_a - r_a a + D_a a_xx
    b_t = s a^2 / (1 + s_a a^2) - (r_b / c) b + D_b b_xx
    c_t = r_c (<a> - c)

c is a hormone produced by all activated cells and homogeneous along the edge
(only the mean <a> enters). It sets the inhibitor lifetime c / r_b. When few
cells are active, c drops, the inhibitor behind a travelling wave decays fast,
the refractory zone shortens and backward waves branch off: triangles
("tents"). With t -> r_a t, x -> x / sqrt(D_a/r_a), s = r_a:

    A_t = sigma A^2 / ((1 + k_s A^2)(k_b + B)) + k_a - A + A_xx
    B_t = sigma A^2 / (1 + k_s A^2) - (rho / C) B + d B_xx
    C_t = rho_c (<A> - C)

with rho = r_b/r_a, k_s = s_a, k_b = s_b, k_a = b_a/r_a, rho_c = r_c/r_a.
Meinhardt's Oliva values: d = 0, rho = 0.14, k_b = 0.1, k_s = 0.25,
rho_c = 1, k_a = 0. Targets: theta = (d, rho, k_a, k_b, k_s, rho_c).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

PARAM_NAMES = ("d", "rho", "k_a", "k_b", "k_s")
PARAM_NAMES_MK = PARAM_NAMES + ("rho_c",)


@dataclass(frozen=True)
class LogUniformBox:
    """Independent log-uniform prior on a box. Works in log10 space."""

    names: tuple
    lo: tuple  # log10 lower bounds
    hi: tuple  # log10 upper bounds

    @property
    def dim(self) -> int:
        return len(self.names)

    def bounds(self, device=None):
        lo = torch.tensor(self.lo, dtype=torch.float32, device=device)
        hi = torch.tensor(self.hi, dtype=torch.float32, device=device)
        return lo, hi

    def sample_log10(self, n: int, generator=None, device=None) -> torch.Tensor:
        lo, hi = self.bounds(device)
        u = torch.rand(n, self.dim, generator=generator, device=device)
        return lo + (hi - lo) * u

    def to_unit(self, log10_theta: torch.Tensor) -> torch.Tensor:
        """Map log10 parameters to [-1, 1]^D (the space the flow models)."""
        lo, hi = self.bounds(log10_theta.device)
        return 2 * (log10_theta - lo) / (hi - lo) - 1

    def from_unit(self, z: torch.Tensor) -> torch.Tensor:
        lo, hi = self.bounds(z.device)
        return lo + (z + 1) * (hi - lo) / 2

    def log_prob_unit(self, z: torch.Tensor) -> torch.Tensor:
        inside = ((z >= -1) & (z <= 1)).all(-1)
        lp = torch.full(z.shape[:-1], -self.dim * torch.log(torch.tensor(2.0)).item(),
                        device=z.device)
        return torch.where(inside, lp, torch.full_like(lp, -float("inf")))


@dataclass(frozen=True)
class RDModel:
    name: str
    prior: LogUniformBox
    # Initial condition around which the field is perturbed: "hss" means the
    # homogeneous steady state (computed in stability.py).
    description: str = ""
    extra: dict = field(default_factory=dict)

    # --- reaction terms -------------------------------------------------
    def reaction(self, A, B, th, sigma):
        """Return (f, g): the reaction parts of A_t and B_t.

        A, B: (batch, N). th: dict of (batch, 1) tensors in linear space.
        sigma: (batch, N) source-density field.
        """
        raise NotImplementedError

    def react_step(self, A, B, th, sigma, dt):
        """One reaction sub-step of length dt. Default: explicit Euler."""
        f, g = self.reaction(A, B, th, sigma)
        return A + dt * f, B + dt * g


# Reaction sub-steps are linearly implicit (first-order Patankar-type IMEX): every
# loss term is linear in the species it removes and is treated implicitly, the
# production terms explicitly. The update is positive for any dt and the loss
# terms are unconditionally stable. Explicit Euler failed for activator-substrate
# draws whose consumption rate sigma*P(A) is large: dt*|lambda(J0)| > 2 turned a
# stable HSS into cell-wise period-2 flips that the bank accepted as patterns
# (see scripts/check_stable_patterns.py and docs/model.md).
INTEGRATOR = "imex-patankar-v1"


class ActivatorInhibitor(RDModel):
    def reaction(self, A, B, th, sigma):
        A2 = A * A
        f = sigma * (A2 / B + th["k_a"]) / (1 + th["k_s"] * A2) - A
        g = th["rho"] * (sigma * A2 - B) + th["k_b"]
        return f, g

    def react_step(self, A, B, th, sigma, dt):
        A2 = A * A
        prod_a = sigma * (A2 / B + th["k_a"]) / (1 + th["k_s"] * A2)
        A_new = (A + dt * prod_a) / (1 + dt)
        B_new = (B + dt * (th["rho"] * sigma * A2 + th["k_b"])) / (1 + dt * th["rho"])
        return A_new, B_new


class ActivatorSubstrate(RDModel):
    def reaction(self, A, B, th, sigma):
        A2 = A * A
        prod = sigma * B * (A2 / (1 + th["k_s"] * A2) + th["k_a"])
        f = prod - A
        g = th["k_b"] - prod - th["rho"] * B
        return f, g

    def react_step(self, A, B, th, sigma, dt):
        A2 = A * A
        P = sigma * (A2 / (1 + th["k_s"] * A2) + th["k_a"])   # consumption per unit substrate
        B_new = (B + dt * th["k_b"]) / (1 + dt * (P + th["rho"]))
        A_new = (A + dt * P * B_new) / (1 + dt)
        return A_new, B_new


class HormoneLifetime(RDModel):
    """Meinhardt-Klingler activator-inhibitor with a global hormone C that sets
    the inhibitor lifetime (see module docstring). The simulator keeps C
    (batch, 1) and passes it as th["C"]; the stability analysis passes C*.
    Initial condition: the rest state plus a sparse set of activated cells, as
    in Meinhardt's program (the rest state is often excitable, not unstable).
    """
    hormone = True
    seed_ic = True
    # Waves here are fronts of width ~1 activator length; Meinhardt's dense
    # tent fields need ~2.6 cells per length. h is a nuisance (photo scale),
    # so its range is widened for this model only.
    nuis_overrides = {"log10_h": (-0.7, 0.5)}

    def reaction(self, A, B, th, sigma):
        P = sigma * A * A / (1 + th["k_s"] * A * A)
        f = P / (th["k_b"] + B) + th["k_a"] - A
        g = P - th["rho"] / th["C"] * B
        return f, g

    def react_step(self, A, B, th, sigma, dt):
        P = sigma * A * A / (1 + th["k_s"] * A * A)
        A_new = (A + dt * (P / (th["k_b"] + B) + th["k_a"])) / (1 + dt)
        B_new = (B + dt * P) / (1 + dt * th["rho"] / th["C"])
        return A_new, B_new

    @staticmethod
    def hormone_step(C, A_mean, th, dt):
        """Linearly implicit step of C_t = rho_c (<A> - C)."""
        return torch.clamp((C + dt * th["rho_c"] * A_mean) / (1 + dt * th["rho_c"]), min=1e-6)


# Prior boxes (log10). Chosen so that a reasonable fraction of draws forms a
# visible pattern; see scripts/preview.py and README for the measured rates.
AI_PRIOR = LogUniformBox(PARAM_NAMES,
                         lo=(-1.0, -1.5, -3.0, -4.0, -4.0),
                         hi=(2.5, 1.0, 0.0, 0.0, 0.0))
AS_PRIOR = LogUniformBox(PARAM_NAMES,
                         lo=(-1.0, -2.0, -3.0, -1.0, -4.0),
                         hi=(2.5, 0.5, 0.0, 1.0, 0.0))

# mk: boxes around Meinhardt's Oliva values (log10 of d = 1e-3 is "no
# inhibitor diffusion"). Provisional; see scripts/probe_hormone.py.
MK_PRIOR = LogUniformBox(PARAM_NAMES_MK,
                         lo=(-3.0, -2.0, -5.0, -2.0, -1.5, -1.5),
                         hi=(1.0, 0.0, -1.0, 0.0, 0.5, 0.5))

MODELS = {
    "ai": ActivatorInhibitor("ai", AI_PRIOR,
                             "Meinhardt activator-inhibitor with saturation"),
    "as": ActivatorSubstrate("as", AS_PRIOR,
                             "Meinhardt activator-substrate depletion"),
    "mk": HormoneLifetime("mk", MK_PRIOR,
                          "Meinhardt-Klingler activator-inhibitor with a hormone-controlled "
                          "inhibitor lifetime (3 components)"),
}


def theta_dict(log10_theta: torch.Tensor, names=PARAM_NAMES) -> dict:
    """(batch, D) log10 tensor -> dict of (batch, 1) linear tensors."""
    lin = torch.pow(10.0, log10_theta)
    return {n: lin[:, i:i + 1] for i, n in enumerate(names)}


# --- nuisance prior (simulation side) -----------------------------------
@dataclass(frozen=True)
class SimNuisancePrior:
    """Nuisance variables xi of the simulator (not inferred).

    h       : grid spacing in units of the activator length sqrt(D_a/r_a).
              Sets the pattern wavelength in cells (photo scale is unknown).
    dt_row  : dimensionless time per image row (the shell's growth rate).
    delta   : amplitude of the frozen source-density fluctuations sigma(x).
    ic_amp  : relative amplitude of the initial perturbation of the HSS.
    """

    log10_h: tuple = (-0.7, 0.0)
    log10_dt_row: tuple = (-1.0, 0.3)
    delta: tuple = (0.0, 0.15)
    ic_amp: tuple = (0.01, 0.3)

    @classmethod
    def for_model(cls, model):
        """The nuisance prior of a model (default, plus the model's nuis_overrides)."""
        return cls(**getattr(model, "nuis_overrides", {}))

    def sample(self, n, generator=None, device=None):
        def U(a, b):
            return a + (b - a) * torch.rand(n, 1, generator=generator, device=device)
        return {
            "h": 10 ** U(*self.log10_h),
            "dt_row": 10 ** U(*self.log10_dt_row),
            "delta": U(*self.delta),
            "ic_amp": U(*self.ic_amp),
        }
