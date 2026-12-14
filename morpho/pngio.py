"""Minimal dependency-free PNG writer (grayscale or RGB, 8-bit)."""
from __future__ import annotations

import struct
import zlib

import numpy as np


def save_png(path, img):
    """img: (H, W) or (H, W, 3) array; floats are assumed in [0, 1]."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    if a.ndim == 2:
        color = 0
        rows = a
    else:
        color = 2
        rows = a.reshape(a.shape[0], -1)
    h = a.shape[0]
    w = a.shape[1]
    raw = b"".join(b"\x00" + rows[i].tobytes() for i in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def tile(images, ncol, pad=2, pad_value=1.0):
    """images: (n, H, W[, 3]) -> one mosaic array."""
    imgs = np.asarray(images, dtype=np.float32)
    n, H, W = imgs.shape[:3]
    nrow = (n + ncol - 1) // ncol
    shape = (nrow * (H + pad) + pad, ncol * (W + pad) + pad) + imgs.shape[3:]
    out = np.full(shape, pad_value, dtype=np.float32)
    for i in range(n):
        r, c = divmod(i, ncol)
        y = pad + r * (H + pad)
        x = pad + c * (W + pad)
        out[y:y + H, x:x + W] = imgs[i]
    return out
