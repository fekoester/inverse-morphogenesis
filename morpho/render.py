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
  5. optical blur (separable Gaussian) and sensor noise; optionally (v2) the
     noise is added before a resolution-loss step (downsample by a random
     factor, then bilinear upsample), mimicking sensor -> JPEG thumbnail ->
     crop upsampling, so the noise is band-limited like in the photos
  6. random horizontal flip
  7. per-image standardisation

RenderConfig() is the original (v1) renderer; RenderConfig.v2() is the
photo-matched variant (no white grain floor, resolution loss, fewer and
weaker specular highlights). RenderConfig.v3() adds a crop-aspect nuisance
(see there). v1 stays the default so old runs reproduce.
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
    specular_amp: tuple = (0.1, 0.5)
    resample_t: tuple = (1.0, 1.0)  # effective resolution along rows (= growth time), fraction of out_size
    resample_x: tuple = (1.0, 1.0)  # same along columns (= space along the lip)
    noise_before_resample: bool = False
    noise_before_blur: bool = False   # v2: grain is band-limited by the optics/JPEG, as in thumbnails
    log10_aspect: tuple = (0.0, 0.0)  # v3: extra squeeze alpha of space relative to time (see v3)
    min_crop: float = 0.12            # v3: smallest crop fraction an aspect change may produce
    version: int = 1

    @classmethod
    def v2(cls, **kw):
        """Photo-matched renderer. The real crops' radial spectrum keeps falling
        (slope ~ -5) above ~30 cycles/crop, whereas v1 renders flatten into a
        white grain floor there. The loss is anisotropic: the body-whorl strip
        is 39-94 px wide across the shell (-> time axis, upsampled to 128 px:
        30-73 % effective resolution) but 160-360 px long (-> space axis, full
        resolution), measured on the 2,346 GBIF crops."""
        d = dict(version=2, blur_sigma=(0.4, 1.0), noise=(0.0, 0.09), resample_t=(0.3, 0.75),
                 resample_x=(1.0, 1.0), noise_before_resample=True, noise_before_blur=True, p_specular=0.1, specular_amp=(0.05, 0.3))
        d.update(kw)
        return cls(**d)

    @classmethod
    def v3(cls, **kw):
        """v2 plus a crop-aspect nuisance. The photo crops map a strip ~3.8x longer along
        space than along time (244 vs 65 px, 10-90 %: 180-345 vs 45-90) onto a square, so line
        slopes ds/dt are divided by ~3.8; physically square windows of the same shells give
        different model-choice answers (report 4h-v). Since model time is only defined up to
        dt_row there is no correct aspect, so it is marginalised: the sampled field window is
        reshaped so that (space extent / time extent) is multiplied by alpha, log10 alpha ~
        U(log10_aspect), keeping the window inside the field (cells and rows shrink or grow,
        never past the edge). alpha > 1 is the photo-style squeeze. The range (0.5-10) holds both
        the squeezed photo crops and physically square windows; at alpha ~ 4 mk-stable renders reach
        the real crops' share of near-vertical line energy (0.86 vs 0.81), at alpha = 1 only 0.21."""
        d = dict(version=3, log10_aspect=(-0.3, 1.0))
        d.update(kw)
        return cls.v2(**d)

    @classmethod
    def named(cls, name: str, **kw):
        return {"v1": cls, "v2": cls.v2, "v3": cls.v3}[name](**kw)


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


def _apply_aspect(cw, chh, alpha, lo):
    """Return crop fractions (cw', chh') with cw'/chh' = alpha * cw/chh, both in [lo, 1].
    alpha > 1 first widens the space window (up to the full field), then shortens the time window;
    alpha < 1 first lengthens the time window, then narrows the space window."""
    up = alpha >= 1
    sq = torch.sqrt(alpha)
    cw_up = torch.clamp(cw * sq, max=1.0)
    ch_up = cw_up * chh / (alpha * cw)
    ch_dn = torch.clamp(chh / sq, max=1.0)
    cw_dn = alpha * cw * ch_dn / chh
    cw2 = torch.where(up, cw_up, cw_dn).clamp(lo, 1.0)
    ch2 = torch.where(up, ch_up, ch_dn).clamp(lo, 1.0)
    return cw2, ch2


def _resample(I, frac_t, frac_x):
    """Per-image, per-axis resolution loss: area-downsample rows to round(frac_t*S) and
    columns to round(frac_x*S), then bilinear back to S x S. Images sharing a target
    shape are processed together."""
    b, _, S, _ = I.shape
    nt = torch.clamp((frac_t * S).round().long(), min=8, max=S)
    nx = torch.clamp((frac_x * S).round().long(), min=8, max=S)
    out = I.clone()
    for t_, x_ in torch.unique(torch.stack([nt, nx], 1), dim=0).tolist():
        if t_ >= S and x_ >= S:
            continue
        m = (nt == t_) & (nx == x_)
        lo = F.interpolate(I[m], size=(t_, x_), mode="area")
        out[m] = F.interpolate(lo, size=(S, S), mode="bilinear", align_corners=False)
    return out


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
    if cfg.log10_aspect[1] > cfg.log10_aspect[0]:
        alpha = 10 ** _U(b, *cfg.log10_aspect, dev, generator)
        cw, chh = _apply_aspect(cw, chh, alpha, cfg.min_crop)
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
        amp = _U(b, *cfg.specular_amp, dev, generator)[:, None, None] * spec[:, None, None]
        I = I + (amp * torch.exp(-((gxx - mx) ** 2 + (gyy - my) ** 2) / (2 * w ** 2)))[:, None]

    # 5. blur + noise (+ resolution loss)
    sigma_b = _U(b, *cfg.blur_sigma, dev, generator)
    sigma_n = _U(b, *cfg.noise, dev, generator)[:, None, None, None]
    if cfg.noise_before_blur:
        I = I + sigma_n * torch.randn(I.shape, generator=generator, device=dev)
    I = _gauss_blur(I, sigma_b)
    if cfg.noise_before_resample and not cfg.noise_before_blur:
        I = I + sigma_n * torch.randn(I.shape, generator=generator, device=dev)
    if cfg.resample_t[0] < 1.0 or cfg.resample_x[0] < 1.0:
        I = _resample(I, _U(b, *cfg.resample_t, dev, generator), _U(b, *cfg.resample_x, dev, generator))
    if not cfg.noise_before_resample and not cfg.noise_before_blur:
        I = I + sigma_n * torch.randn(I.shape, generator=generator, device=dev)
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
