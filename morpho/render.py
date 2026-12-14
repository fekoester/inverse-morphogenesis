"""Nuisance renderer: clean space-time field -> photo-like grayscale image.

Applied online on the GPU every time a bank sample is used, so each epoch sees
new nuisance draws (domain randomisation). Everything here is a nuisance
variable xi and is marginalised by NPE training.

Pipeline (all batched):
  1. random crop + small rotation + shear + quadratic bend (shell curvature),
     resampled to out_size x out_size with grid_sample
  2. pigment transfer: sigmoid threshold with random threshold and gain, or a
     gamma curve
  3. colours: background / pigment grey levels, optional inversion
  4. lighting: linear gradient, radial fall-off, optional specular blob
  5. optical blur (separable Gaussian) and sensor noise
  6. random horizontal flip
  7. per-image standardisation
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RenderConfig:
    out_size: int = 128
    crop_w: tuple = (0.35, 1.0)     # fraction of cells
    crop_h: tuple = (0.5, 1.0)      # fraction of rows
    rot_deg: float = 8.0
    shear: float = 0.15
    bend: float = 0.15              # quadratic bend amplitude (fraction of height)
    thr: tuple = (0.1, 0.6)
    log10_gain: tuple = (0.7, 1.5)
    p_gamma: float = 0.3            # probability of a gamma curve instead of a sigmoid
    gamma: tuple = (0.5, 2.0)
    bg: tuple = (0.55, 1.0)
    fg: tuple = (0.0, 0.45)
    p_invert: float = 0.1
    light: float = 0.3
    radial: float = 0.3
    p_specular: float = 0.3
    blur_sigma: tuple = (0.0, 1.5)
    noise: tuple = (0.0, 0.05)
    p_hflip: float = 0.5
    p_vflip: float = 0.0            # growth direction is canonicalised during curation


def _U(n, lo, hi, dev, gen):
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=dev)


def _gauss_blur(x, sigma):
    """x: (b,1,H,W), sigma: (b,) in pixels (0 allowed)."""
    radius = 4
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    s = torch.clamp(sigma, min=1e-3)[:, None]
    k = torch.exp(-0.5 * (t[None, :] / s) ** 2)
    k = k / k.sum(-1, keepdim=True)  # (b, K)
    b, _, H, W = x.shape
    # grouped conv: one kernel per image
    xr = x.reshape(1, b, H, W)
    kh = k[:, None, None, :]   # (b,1,1,K)
    kv = k[:, None, :, None]   # (b,1,K,1)
    xr = F.conv2d(F.pad(xr, (radius, radius, 0, 0), mode="reflect"), kh, groups=b)
    xr = F.conv2d(F.pad(xr, (0, 0, radius, radius), mode="reflect"), kv, groups=b)
    return xr.reshape(b, 1, H, W)


@torch.no_grad()
def render(field: torch.Tensor, cfg: RenderConfig = RenderConfig(), generator=None,
           return_raw: bool = False):
    """field: (b, rows, cells) in [0, 1] (uint8/255 from the bank). Returns (b,1,S,S)."""
    dev = field.device
    b = field.shape[0]
    S = cfg.out_size
    x = field.float()[:, None]  # (b,1,R,C)
    if x.max() > 1.5:
        x = x / 255.0

    # 1. geometry: build sampling grid in normalised coords [-1,1]
    cw = _U(b, *cfg.crop_w, dev, generator)
    chh = _U(b, *cfg.crop_h, dev, generator)
    cx = (1 - cw) * (2 * torch.rand(b, generator=generator, device=dev) - 1)
    cy = (1 - chh) * (2 * torch.rand(b, generator=generator, device=dev) - 1)
    th = _U(b, -cfg.rot_deg, cfg.rot_deg, dev, generator) * math.pi / 180
    sh = _U(b, -cfg.shear, cfg.shear, dev, generator)
    bend = _U(b, -cfg.bend, cfg.bend, dev, generator)
    lin = torch.linspace(-1, 1, S, device=dev)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    gx = gx[None].expand(b, S, S)
    gy = gy[None].expand(b, S, S)
    gy = gy + bend[:, None, None] * (gx ** 2 - 1 / 3)
    gx = gx + sh[:, None, None] * gy
    c, s = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    rx = c * gx - s * gy
    ry = s * gx + c * gy
    sx = cx[:, None, None] + cw[:, None, None] * rx
    sy = cy[:, None, None] + chh[:, None, None] * ry
    grid = torch.stack([sx, sy], -1)
    img = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=True)

    # 2. pigment transfer
    thr = _U(b, *cfg.thr, dev, generator)[:, None, None, None]
    gain = (10 ** _U(b, *cfg.log10_gain, dev, generator))[:, None, None, None]
    sig = torch.sigmoid(gain * (img - thr))
    gam = _U(b, *cfg.gamma, dev, generator)[:, None, None, None]
    gpow = torch.clamp(img, 0, 1) ** gam
    use_gamma = (torch.rand(b, generator=generator, device=dev) < cfg.p_gamma)[:, None, None, None]
    p = torch.where(use_gamma, gpow, sig)
    # a threshold that erases the pattern gives an uninformative image; photos
    # always show the pattern, so fall back to the linear pigment curve there
    flat = (p.std(dim=(1, 2, 3)) < 0.03)[:, None, None, None]
    p = torch.where(flat, torch.clamp(img, 0, 1), p)

    # 3. colours
    bg = _U(b, *cfg.bg, dev, generator)[:, None, None, None]
    fg = _U(b, *cfg.fg, dev, generator)[:, None, None, None]
    inv = (torch.rand(b, generator=generator, device=dev) < cfg.p_invert)[:, None, None, None]
    bg, fg = torch.where(inv, fg, bg), torch.where(inv, bg, fg)
    I = bg + (fg - bg) * p

    # 4. lighting
    ang = _U(b, 0, 2 * math.pi, dev, generator)[:, None, None]
    L = _U(b, -cfg.light, cfg.light, dev, generator)[:, None, None]
    R = _U(b, 0, cfg.radial, dev, generator)[:, None, None]
    gxx, gyy = torch.meshgrid(lin, lin, indexing="xy")
    shade = 1 + L * (torch.cos(ang) * gxx + torch.sin(ang) * gyy) - R * (gxx ** 2 + gyy ** 2) / 2
    I = I * shade[:, None]
    spec = (torch.rand(b, generator=generator, device=dev) < cfg.p_specular)
    if spec.any():
        mx = _U(b, -0.8, 0.8, dev, generator)[:, None, None]
        my = _U(b, -0.8, 0.8, dev, generator)[:, None, None]
        w = _U(b, 0.05, 0.3, dev, generator)[:, None, None]
        amp = _U(b, 0.1, 0.5, dev, generator)[:, None, None] * spec[:, None, None]
        I = I + (amp * torch.exp(-((gxx - mx) ** 2 + (gyy - my) ** 2) / (2 * w ** 2)))[:, None]

    # 5. blur + noise
    I = _gauss_blur(I, _U(b, *cfg.blur_sigma, dev, generator))
    I = I + _U(b, *cfg.noise, dev, generator)[:, None, None, None] * torch.randn(
        I.shape, generator=generator, device=dev)
    I = torch.clamp(I, 0, 1)

    # 6. flips
    hf = torch.rand(b, generator=generator, device=dev) < cfg.p_hflip
    I = torch.where(hf[:, None, None, None], torch.flip(I, dims=[3]), I)
    vf = torch.rand(b, generator=generator, device=dev) < cfg.p_vflip
    I = torch.where(vf[:, None, None, None], torch.flip(I, dims=[2]), I)

    if return_raw:
        return I
    return standardize(I)


def standardize(I):
    m = I.mean(dim=(1, 2, 3), keepdim=True)
    s = I.std(dim=(1, 2, 3), keepdim=True)
    return (I - m) / (s + 1e-3)


def to_bank_uint8(A_rows: torch.Tensor) -> torch.Tensor:
    """Normalise a clean field by its 99th percentile and quantise to uint8.

    The absolute amplitude of A carries no information a photo could recover
    (pigment transfer is unknown), so it is removed here.
    """
    flat = A_rows.reshape(A_rows.shape[0], -1)
    q = torch.quantile(flat.float(), 0.99, dim=1).clamp(min=1e-8)
    x = torch.clamp(A_rows / q[:, None, None], 0, 1)
    return (x * 255 + 0.5).to(torch.uint8)
