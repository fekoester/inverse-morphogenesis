#!/usr/bin/env python
"""Report GPU load and optionally wait until enough VRAM is free.

Works with ROCm (rocm-smi) and CUDA (nvidia-smi); falls back to torch.

  python scripts/gpu_status.py                 # print status
  python scripts/gpu_status.py --wait-free-gb 6 --max-busy 60 --poll 120
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time


def rocm_status():
    out = subprocess.run(["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"],
                         capture_output=True, text=True, timeout=30).stdout
    data = json.loads(out)
    res = []
    for card, v in data.items():
        if not card.startswith("card"):
            continue
        total = int(v.get("VRAM Total Memory (B)", 0))
        used = int(v.get("VRAM Total Used Memory (B)", 0))
        busy = float(re.sub(r"[^0-9.]", "", str(v.get("GPU use (%)", "0"))) or 0)
        res.append({"gpu": card, "total_gb": total / 2**30, "free_gb": (total - used) / 2**30,
                    "busy_pct": busy})
    return res


def nvidia_status():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         timeout=30).stdout
    res = []
    for line in out.strip().splitlines():
        i, tot, used, util = [x.strip() for x in line.split(",")]
        res.append({"gpu": i, "total_gb": float(tot) / 1024, "free_gb": (float(tot) - float(used)) / 1024,
                    "busy_pct": float(util)})
    return res


def status(n_samples=5, gap=2.0):
    """Worst case over a few readings (instantaneous GPU use flickers)."""
    reads = [_status_once()]
    for _ in range(n_samples - 1):
        time.sleep(gap)
        reads.append(_status_once())
    if not reads[0]:
        return []
    out = []
    for i, s in enumerate(reads[0]):
        out.append({**s, "free_gb": min(r[i]["free_gb"] for r in reads),
                    "busy_pct": max(r[i]["busy_pct"] for r in reads)})
    return out


def _status_once():
    if shutil.which("rocm-smi"):
        return rocm_status()
    if shutil.which("nvidia-smi"):
        return nvidia_status()
    import torch
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        return [{"gpu": "0", "total_gb": total / 2**30, "free_gb": free / 2**30, "busy_pct": float("nan")}]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-free-gb", type=float, default=None)
    ap.add_argument("--max-busy", type=float, default=100.0, help="also wait until GPU use %% <= this")
    ap.add_argument("--poll", type=float, default=120.0)
    ap.add_argument("--timeout-h", type=float, default=48.0)
    a = ap.parse_args()
    t0 = time.time()
    while True:
        st = status()
        for s in st:
            print(f"[{time.strftime('%H:%M:%S')}] gpu {s['gpu']}: free {s['free_gb']:.1f}/{s['total_gb']:.1f} GB, "
                  f"busy {s['busy_pct']:.0f}%", flush=True)
        if a.wait_free_gb is None:
            return 0 if st else 1
        if st and st[0]["free_gb"] >= a.wait_free_gb and st[0]["busy_pct"] <= a.max_busy:
            return 0
        if time.time() - t0 > a.timeout_h * 3600:
            print("timed out waiting for the GPU", file=sys.stderr)
            return 2
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
