"""Conditional neural spline flow (rational-quadratic coupling, Durkan et al. 2019).

Pure PyTorch, no extra dependencies (works with ROCm builds).

The flow models y in R^D. Parameters live in the prior box, mapped to
z in (-1, 1)^D by LogUniformBox.to_unit, and then to y = atanh(z), so the
posterior support equals the prior support exactly:
    log q(z | x) = log q_flow(y | x) - sum log(1 - z^2).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_Z = 1e-6


def rq_spline(x, W, H, D, inverse=False, B=3.0, min_w=1e-3, min_h=1e-3, min_d=1e-3):
    """Elementwise monotone rational-quadratic spline on [-B, B], identity outside.

    x: (...,). W, H: (..., K) unnormalised widths/heights. D: (..., K-1) unnormalised
    interior derivatives. Returns (y, logabsdet) elementwise.
    """
    K = W.shape[-1]
    inside = (x >= -B) & (x <= B)
    xc = torch.clamp(x, -B, B)

    w = F.softmax(W, -1)
    w = min_w + (1 - min_w * K) * w
    h = F.softmax(H, -1)
    h = min_h + (1 - min_h * K) * h
    cw = F.pad(torch.cumsum(w, -1), (1, 0))
    cw = 2 * B * cw - B
    cw[..., 0] = -B
    cw[..., -1] = B
    ch = F.pad(torch.cumsum(h, -1), (1, 0))
    ch = 2 * B * ch - B
    ch[..., 0] = -B
    ch[..., -1] = B
    w = cw[..., 1:] - cw[..., :-1]
    h = ch[..., 1:] - ch[..., :-1]
    d = min_d + F.softplus(D)
    one = torch.ones_like(d[..., :1])
    d = torch.cat([one, d, one], -1)  # boundary derivatives = 1 (match identity tails)

    knots = ch if inverse else cw
    idx = torch.searchsorted(knots[..., 1:-1].contiguous(), xc[..., None].contiguous())
    idx = idx.clamp(0, K - 1)

    def g(t):
        return torch.gather(t, -1, idx)[..., 0]
    x_k, y_k = g(cw[..., :-1]), g(ch[..., :-1])
    w_k, h_k = g(w), g(h)
    d_k, d_k1 = g(d[..., :-1]), g(d[..., 1:])
    s_k = h_k / w_k

    if not inverse:
        xi = (xc - x_k) / w_k
        num = h_k * (s_k * xi ** 2 + d_k * xi * (1 - xi))
        den = s_k + (d_k1 + d_k - 2 * s_k) * xi * (1 - xi)
        y = y_k + num / den
        dnum = s_k ** 2 * (d_k1 * xi ** 2 + 2 * s_k * xi * (1 - xi) + d_k * (1 - xi) ** 2)
        lad = torch.log(dnum) - 2 * torch.log(den)
    else:
        yy = xc - y_k
        a = h_k * (s_k - d_k) + yy * (d_k1 + d_k - 2 * s_k)
        b = h_k * d_k - yy * (d_k1 + d_k - 2 * s_k)
        c = -s_k * yy
        disc = torch.clamp(b ** 2 - 4 * a * c, min=0)
        xi = (2 * c) / (-b - torch.sqrt(disc))
        y = xi * w_k + x_k
        den = s_k + (d_k1 + d_k - 2 * s_k) * xi * (1 - xi)
        dnum = s_k ** 2 * (d_k1 * xi ** 2 + 2 * s_k * xi * (1 - xi) + d_k * (1 - xi) ** 2)
        lad = -(torch.log(dnum) - 2 * torch.log(den))
    y = torch.where(inside, y, x)
    lad = torch.where(inside, lad, torch.zeros_like(lad))
    return y, lad


class MLP(nn.Module):
    def __init__(self, din, dout, hidden=256, depth=2):
        super().__init__()
        layers = []
        d = din
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers += [nn.Linear(d, dout)]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class Coupling(nn.Module):
    def __init__(self, dim, mask, ctx_dim, bins=8, hidden=256, B=3.0):
        super().__init__()
        self.register_buffer("mask", mask.bool())
        self.n_id = int(mask.sum())
        self.n_tr = dim - self.n_id
        self.bins = bins
        self.B = B
        self.net = MLP(self.n_id + ctx_dim, self.n_tr * (3 * bins - 1), hidden)

    def _params(self, x_id, ctx):
        p = self.net(torch.cat([x_id, ctx], -1)).view(-1, self.n_tr, 3 * self.bins - 1)
        K = self.bins
        return p[..., :K], p[..., K:2 * K], p[..., 2 * K:]

    def forward(self, x, ctx):  # data -> latent
        x_id, x_tr = x[:, self.mask], x[:, ~self.mask]
        W, H, D = self._params(x_id, ctx)
        y_tr, lad = rq_spline(x_tr, W, H, D, inverse=False, B=self.B)
        y = x.clone()
        y[:, ~self.mask] = y_tr
        return y, lad.sum(-1)

    def inverse(self, y, ctx):
        y_id, y_tr = y[:, self.mask], y[:, ~self.mask]
        W, H, D = self._params(y_id, ctx)
        x_tr, lad = rq_spline(y_tr, W, H, D, inverse=True, B=self.B)
        x = y.clone()
        x[:, ~self.mask] = x_tr
        return x, lad.sum(-1)


class ActNorm(nn.Module):
    """Learned affine per dimension (data-initialised scale is not needed here)."""

    def __init__(self, dim):
        super().__init__()
        self.loc = nn.Parameter(torch.zeros(dim))
        self.log_scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x, ctx=None):
        return (x - self.loc) * torch.exp(-self.log_scale), -self.log_scale.sum().expand(x.shape[0])

    def inverse(self, y, ctx=None):
        return y * torch.exp(self.log_scale) + self.loc, self.log_scale.sum().expand(y.shape[0])


class ConditionalNSF(nn.Module):
    def __init__(self, dim, ctx_dim, n_layers=8, bins=8, hidden=256, seed=0):
        super().__init__()
        self.dim = dim
        g = torch.Generator().manual_seed(seed)
        layers = [ActNorm(dim)]
        for i in range(n_layers):
            perm = torch.randperm(dim, generator=g)
            mask = torch.zeros(dim)
            mask[perm[: dim // 2]] = 1
            layers.append(Coupling(dim, mask, ctx_dim, bins, hidden))
        self.layers = nn.ModuleList(layers)

    def log_prob_y(self, y, ctx):
        lad_total = torch.zeros(y.shape[0], device=y.device)
        u = y
        for layer in self.layers:
            u, lad = layer(u, ctx)
            lad_total = lad_total + lad
        base = -0.5 * (u ** 2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi)
        return base + lad_total

    @torch.no_grad()
    def sample_y(self, n, ctx):
        """ctx: (b, C). Returns (n, b, D)."""
        b = ctx.shape[0]
        c = ctx.repeat(n, 1)
        u = torch.randn(n * b, self.dim, device=ctx.device)
        for layer in reversed(self.layers):
            u, _ = layer.inverse(u, c)
        return u.view(n, b, self.dim)

    # --- prior-box parametrisation ------------------------------------------
    @staticmethod
    def z_to_y(z):
        z = torch.clamp(z, -1 + EPS_Z, 1 - EPS_Z)
        return torch.atanh(z)

    def log_prob_z(self, z, ctx):
        z = torch.clamp(z, -1 + EPS_Z, 1 - EPS_Z)
        y = torch.atanh(z)
        return self.log_prob_y(y, ctx) - torch.log1p(-z * z).sum(-1)

    @torch.no_grad()
    def sample_z(self, n, ctx):
        return torch.tanh(self.sample_y(n, ctx))
