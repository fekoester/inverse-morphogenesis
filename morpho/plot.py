"""Tiny raster plotting helpers (numpy only), so the GPU box needs no matplotlib."""
from __future__ import annotations

import numpy as np


def _canvas(h, w):
    return np.ones((h, w, 3), dtype=np.float32)


def _frame(img, m=4):
    img[m, m:-m] = 0
    img[-m - 1, m:-m] = 0
    img[m:-m, m] = 0
    img[m:-m, -m - 1] = 0
    return img


def bars(values, expected=None, h=120, w=200, color=(0.2, 0.4, 0.8)):
    v = np.asarray(values, dtype=float)
    img = _canvas(h, w)
    top = max(v.max(), expected or 0) * 1.15 + 1e-9
    bw = (w - 10) / len(v)
    for i, x in enumerate(v):
        x0 = int(5 + i * bw)
        x1 = int(5 + (i + 1) * bw) - 1
        y0 = int(h - 5 - (h - 10) * x / top)
        img[y0:h - 5, x0:x1] = color
    if expected is not None:
        y = int(h - 5 - (h - 10) * expected / top)
        img[y, 5:w - 5] = (0.9, 0.1, 0.1)
    return _frame(img)


def scatter(x, y, lo, hi, h=200, w=200, color=(0.1, 0.3, 0.7), diag=True):
    img = _canvas(h, w)
    if diag:
        for t in np.linspace(0, 1, 400):
            img[int((h - 9) * (1 - t)) + 4, int((w - 9) * t) + 4] = (0.85, 0.2, 0.2)
    xs = np.clip((np.asarray(x) - lo) / (hi - lo), 0, 1)
    ys = np.clip((np.asarray(y) - lo) / (hi - lo), 0, 1)
    for a, b in zip(xs, ys):
        img[int((h - 9) * (1 - b)) + 4, int((w - 9) * a) + 4] = color
    return _frame(img)


def curve(x, y, h=200, w=200):
    img = _canvas(h, w)
    for t in np.linspace(0, 1, 400):
        img[int((h - 9) * (1 - t)) + 4, int((w - 9) * t) + 4] = (0.6, 0.6, 0.6)
    for a, b in zip(np.interp(np.linspace(0, 1, 800), x, x), np.interp(np.linspace(0, 1, 800), x, y)):
        r, c = int((h - 9) * (1 - b)) + 4, int((w - 9) * a) + 4
        img[max(r - 1, 0):r + 1, max(c - 1, 0):c + 1] = (0.1, 0.3, 0.8)
    return _frame(img)


def hstack(imgs, pad=6):
    h = max(i.shape[0] for i in imgs)
    out = [np.pad(i, ((0, h - i.shape[0]), (0, pad), (0, 0)), constant_values=1) for i in imgs]
    return np.concatenate(out, 1)
