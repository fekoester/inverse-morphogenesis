import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morpho.flows import ConditionalNSF, rq_spline  # noqa: E402
from morpho.models import MODELS, SimNuisancePrior, theta_dict  # noqa: E402
from morpho.render import RenderConfig, render, to_bank_uint8  # noqa: E402
from morpho.simulate import SimConfig, diffuse, neumann_eigs, pattern_score, simulate  # noqa: E402
from morpho.stability import dispersion, hss, jacobian, stability_summary  # noqa: E402


def test_spline_roundtrip_and_logdet():
    torch.manual_seed(0)
    x = (torch.randn(1000) * 2).double()
    W, H, D = (torch.randn(1000, 8).double(), torch.randn(1000, 8).double(),
               torch.randn(1000, 7).double())
    y, lad = rq_spline(x, W, H, D)
    x2, lad_inv = rq_spline(y, W, H, D, inverse=True)
    assert torch.allclose(x, x2, atol=1e-8)
    assert torch.allclose(lad, -lad_inv, atol=1e-8)
    eps = 1e-5
    yp, _ = rq_spline(x + eps, W, H, D)
    ym, _ = rq_spline(x - eps, W, H, D)
    num = torch.log((yp - ym) / (2 * eps))
    assert (num - lad).abs().max() < 1e-4


def test_flow_inverse_and_normalisation():
    torch.manual_seed(0)
    flow = ConditionalNSF(dim=2, ctx_dim=3, n_layers=4).double()
    for p in flow.parameters():  # random, non-trivial but resolvable on the grid
        torch.nn.init.normal_(p, std=0.05)
    ctx = torch.randn(1, 3).double()
    # exact consistency: log q(y) along the inverse path = log N(u) - sum log|dy/du|
    u = torch.randn(2000, 2).double()
    c = ctx.expand(2000, 3)
    y, lad = u, torch.zeros(2000).double()
    with torch.no_grad():
        for layer in reversed(flow.layers):
            y, l_ = layer.inverse(y, c)
            lad = lad + l_
        lq = flow.log_prob_y(y, c)
    ref = -0.5 * (u ** 2).sum(-1) - math.log(2 * math.pi) - lad
    assert (lq - ref).abs().max() < 1e-8
    # density integrates to ~1 over a grid in y
    g = torch.linspace(-8, 8, 400).double()
    Y = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    with torch.no_grad():
        lp = flow.log_prob_y(Y, ctx.expand(Y.shape[0], 3))
    mass = lp.exp().sum() * (g[1] - g[0]) ** 2
    assert abs(mass.item() - 1) < 0.03, mass.item()
    # in the box parametrisation, mass over (-1,1)^2 is also ~1
    gz = torch.linspace(-1 + 1e-4, 1 - 1e-4, 800).double()
    Z = torch.stack(torch.meshgrid(gz, gz, indexing="ij"), -1).reshape(-1, 2)
    with torch.no_grad():
        lpz = flow.log_prob_z(Z, ctx.expand(Z.shape[0], 3))
    massz = lpz.exp().sum() * (gz[1] - gz[0]) ** 2
    assert abs(massz.item() - 1) < 0.05, massz.item()


def test_diffusion_propagator_exact():
    N = 12
    h = torch.tensor([[0.6]])
    L = torch.zeros(N, N)
    for i in range(N):
        L[i, i] = -2
        if i > 0:
            L[i, i - 1] = 1
        if i < N - 1:
            L[i, i + 1] = 1
    L[0, 0] = L[-1, -1] = -1  # no-flux, cell-centred
    L = L / h[0, 0] ** 2
    u = torch.rand(1, N)
    ref = torch.linalg.matrix_exp(0.37 * L.double()) @ u[0].double()
    got = diffuse(u, torch.exp(-0.37 * neumann_eigs(N, h)))[0]
    assert torch.allclose(ref.float(), got, atol=1e-5)


def test_hss_is_fixed_point():
    for m in ("ai", "as"):
        th = MODELS[m].prior.sample_log10(256, generator=torch.Generator().manual_seed(1))
        A, B, _ = hss(m, th)
        f, g = MODELS[m].reaction(A.double(), B.double(),
                                  {k: v.double() for k, v in theta_dict(th.double()).items()},
                                  torch.ones_like(A).double())
        assert f.abs().max() < 1e-4 and g.abs().max() < 1e-4 * (1 + B.abs().max())


def test_linear_growth_rate_matches_dispersion():
    """Simulate a tiny single-mode perturbation and compare its growth with lambda(k)."""
    torch.manual_seed(0)
    m = "ai"
    th = torch.tensor([[2.0, 0.0, -1.0, -2.0, -3.0]])  # d=100, rho=1: Turing regime
    st = stability_summary(m, th)
    assert bool(st["turing"][0])
    N, h = 256, 0.25
    A0, B0, _ = hss(m, th)
    J = jacobian(m, th, A0, B0)
    j = 12  # mode index of the cos(pi j (x+1/2)/N) eigenfunction
    k = torch.tensor([math.sqrt((2 - 2 * math.cos(math.pi * j / N))) / h])
    re, im = dispersion(J, torch.tensor([[100.0]]), k)
    # direct linear integration of the mode amplitude (eigenvector growth) via the simulator
    x = (torch.arange(N) + 0.5)
    mode = torch.cos(math.pi * j * x / N)[None]
    th_d = theta_dict(th)
    A = (A0 * (1 + 1e-6 * mode)).double()
    B = B0.expand(1, N).clone().double()
    dt = 1e-3
    lam = neumann_eigs(N, torch.tensor([[h]]))
    mA, mB = torch.exp(-dt * lam.double()), torch.exp(-dt * 100.0 * lam.double())
    amps = []
    for step in range(4000):
        f, g = MODELS[m].reaction(A, B, {kk: v.double() for kk, v in th_d.items()},
                                  torch.ones_like(A))
        A = diffuse(A + dt * f, mA)
        B = diffuse(B + dt * g, mB)
        if step % 1000 == 999:
            amps.append(((A - A.mean()) * mode).sum().abs().item())
    rate = math.log(amps[-1] / amps[0]) / (dt * 3000)
    assert abs(rate - re.item()) / abs(re.item()) < 0.1, (rate, re.item())


def test_simulate_and_render_shapes():
    g = torch.Generator().manual_seed(0)
    th = MODELS["as"].prior.sample_log10(8, generator=g)
    nu = SimNuisancePrior().sample(8, generator=g)
    A, ok, info = simulate("as", th, nu, SimConfig(n_cells=64, n_rows=32, burn_rows=8), generator=g)
    assert A.shape == (8, 32, 64) and ok.dtype == torch.bool
    u8 = to_bank_uint8(A)
    img = render(u8, RenderConfig(out_size=48), generator=g)
    assert img.shape == (8, 1, 48, 48) and torch.isfinite(img).all()


def test_stiff_stable_as_draw_stays_flat():
    """Regression: explicit Euler turned this linearly stable AS draw (dt*|lambda(J0)| ~ 8)
    into cell-wise period-2 flips with pattern score ~0.2. The IMEX step must relax to the HSS."""
    from morpho.simulate import pattern_score
    th = torch.tensor([[-0.9147, -0.1322, -0.6913, 0.9729, -3.7768]])
    assert int(stability_summary("as", th)["regime"][0]) == 0
    nu = {"h": torch.tensor([[0.4577]]), "dt_row": torch.tensor([[1.7568]]),
          "delta": torch.tensor([[0.0811]]), "ic_amp": torch.tensor([[0.2989]])}
    A, ok, _ = simulate("as", th, nu, SimConfig(), generator=torch.Generator().manual_seed(5))
    assert bool(ok[0])
    assert float(pattern_score(A)[0]) < 0.05


def test_render_v2_band_limits_time_axis():
    """v2: finite, standardised output; the resolution loss acts on rows (growth time) only,
    so high-frequency power along time is removed while it survives along space."""
    g = torch.Generator().manual_seed(0)
    field = (torch.rand(32, 128, 256, generator=g) * 255).to(torch.uint8)   # white noise field
    geo = dict(out_size=64, blur_sigma=(0.0, 0.0), noise=(0.0, 0.0), p_specular=0.0,
               crop_w=(1.0, 1.0), crop_h=(1.0, 1.0), rot_deg=0.0, shear=0.0, bend=0.0)

    def ratio(c):
        img = render(field, c, generator=torch.Generator().manual_seed(1))
        assert img.shape == (32, 1, 64, 64) and torch.isfinite(img).all()
        P = torch.fft.fft2(img[:, 0]).abs() ** 2
        return (P[:, 24:41, 0].mean() / P[:, 0, 24:41].mean()).item()   # high temporal / high spatial
    r1, r2 = ratio(RenderConfig(**geo)), ratio(RenderConfig.v2(**geo, resample_t=(0.3, 0.3)))
    assert r1 > 0.5 and r2 < 0.3 * r1



def test_render_v3_aspect_nuisance():
    """v3: with an empty aspect range it is exactly v2 (same random stream); _apply_aspect
    multiplies the window's space/time extent ratio by alpha while staying inside the field;
    alpha > 1 makes oblique space-time lines steeper (closer to the time axis), as the photo crops do."""
    from morpho.render import _apply_aspect
    g = torch.Generator().manual_seed(0)
    field = (torch.rand(16, 128, 256, generator=g) * 255).to(torch.uint8)
    a = render(field, RenderConfig.v2(out_size=64), generator=torch.Generator().manual_seed(3))
    b = render(field, RenderConfig.v3(out_size=64, log10_aspect=(0.0, 0.0)), generator=torch.Generator().manual_seed(3))
    assert torch.equal(a, b)

    n = 4000
    cw, ch = 0.35 + 0.65 * torch.rand(n, generator=g), 0.5 + 0.5 * torch.rand(n, generator=g)
    al = 10 ** (-0.3 + torch.rand(n, generator=g))
    cw2, ch2 = _apply_aspect(cw, ch, al, 0.12)
    assert (cw2 <= 1).all() and (ch2 <= 1).all() and (cw2 >= 0.12).all() and (ch2 >= 0.12).all()
    ok = (ch2 > 0.12 + 1e-6) & (cw2 > 0.12 + 1e-6)
    assert ok.float().mean() > 0.9
    assert torch.allclose((cw2 / ch2)[ok], (al * cw / ch)[ok], rtol=1e-4)

    # diagonal stripes A(t, x) = sin(2 pi (x - t) / 16): under squeeze alpha=4 the line angle to the time axis drops
    t, x = torch.meshgrid(torch.arange(128.0), torch.arange(256.0), indexing="ij")
    f = ((torch.sin(2 * torch.pi * (x - t) / 16) + 1) * 127).to(torch.uint8)[None].repeat(8, 1, 1)
    geo = dict(out_size=64, crop_w=(0.5, 0.5), crop_h=(1.0, 1.0), rot_deg=0.0, shear=0.0, bend=0.0, p_hflip=0.0,
               blur_sigma=(0.0, 0.0), noise=(0.0, 0.0), resample_t=(1.0, 1.0), p_specular=0.0, light=0.0, radial=0.0)

    def angle(c):
        I = render(f, c, generator=torch.Generator().manual_seed(5))[:, 0]
        P = torch.fft.fft2(I - I.mean((1, 2), keepdim=True)).abs() ** 2
        k = torch.fft.fftfreq(64)
        kt, kx = torch.meshgrid(k, k, indexing="ij")
        w = P.mean(0)
        # line direction is perpendicular to the wavevector; angle of the line to the time axis = atan(|kt|/|kx|)
        return torch.rad2deg(torch.atan((w * kt.abs()).sum() / (w * kx.abs()).sum())).item()
    a1 = angle(RenderConfig.v3(**geo, log10_aspect=(0.0, 0.0)))
    a4 = angle(RenderConfig.v3(**geo, log10_aspect=(0.6, 0.6000001)))
    assert a4 < 0.6 * a1, (a1, a4)

def test_mk_hss_and_oliva_triangles():
    """mk: the HSS (with C* = A*) is a fixed point; Meinhardt's Oliva values give a
    linearly stable (excitable) rest state that nevertheless forms waves running
    in both directions (triangles), with a varying hormone level."""
    from morpho.stability import stability_summary
    th = MODELS["mk"].prior.sample_log10(256, generator=torch.Generator().manual_seed(2))
    A, B, _ = hss("mk", th)
    thd = {k: v.double() for k, v in theta_dict(th.double(), MODELS["mk"].prior.names).items()}
    thd["C"] = A.double()
    f, g = MODELS["mk"].reaction(A.double(), B.double(), thd, torch.ones_like(A).double())
    assert f.abs().max() < 1e-4 and g.abs().max() < 1e-4 * (1 + B.abs().max())

    oliva = torch.log10(torch.tensor([[1e-3, 0.14, 1e-5, 0.1, 0.25, 1.0]]))
    st = stability_summary("mk", oliva)
    assert int(st["regime"][0]) == 0 and float(st["max_re"][0]) < 0
    nu = {"h": torch.tensor([[1.0]]), "dt_row": torch.tensor([[1.2]]), "delta": torch.tensor([[0.04]]),
          "ic_amp": torch.tensor([[0.3]])}
    Af, ok, info = simulate("mk", oliva, nu, SimConfig(n_cells=256, n_rows=128, burn_rows=64),
                            generator=torch.Generator().manual_seed(0))
    assert ok.all() and pattern_score(Af)[0] > 0.05 and info["C"].std() > 1e-3
    # waves in both directions: centre-of-activity shifts with both signs between rows
    x = Af[0] / Af[0].amax()
    gx = x[:, 2:] - x[:, :-2]
    gt = x[2:, 1:-1] - x[:-2, 1:-1]
    m = (gx[1:-1].abs() > 0.05) & (gt.abs() > 0.05)
    vel = -gt[m] / gx[1:-1][m]          # local front velocity dx/dt
    assert (vel > 0.2).float().mean() > 0.2 and (vel < -0.2).float().mean() > 0.2
