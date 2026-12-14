"""Read access to a simulation bank written by scripts/make_bank.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models import LogUniformBox


class Bank:
    def __init__(self, root, model, shards=None):
        d = Path(root) / model
        f_paths = sorted(d.glob("fields_*.npy"))
        f_paths = [p for p in f_paths if ".tmp" not in p.name]
        if shards is not None:
            f_paths = [f_paths[i] for i in shards]
        if not f_paths:
            raise FileNotFoundError(f"no shards in {d}")
        self.fields = [np.load(p, mmap_mode="r") for p in f_paths]
        metas = [torch.load(p.with_name(p.name.replace("fields_", "meta_").replace(".npy", ".pt")),
                            weights_only=False) for p in f_paths]
        self.meta0 = metas[0]
        self.log10_theta = torch.cat([m["log10_theta"] for m in metas])
        self.stab = {k: torch.cat([m["stab"][k] for m in metas]) for k in metas[0]["stab"]}
        self.sizes = [f.shape[0] for f in self.fields]
        self.offsets = np.cumsum([0] + self.sizes)
        self.prior = LogUniformBox(tuple(self.meta0["param_names"]), tuple(self.meta0["prior_lo"]),
                                   tuple(self.meta0["prior_hi"]))
        self.n_simulated = sum(m["n_simulated"] for m in metas)

    def __len__(self):
        return int(self.offsets[-1])

    def get(self, idx):
        """idx: 1D numpy int array -> (uint8 tensor (b,R,C), log10_theta (b,D))."""
        idx = np.asarray(idx)
        shard = np.searchsorted(self.offsets, idx, side="right") - 1
        out = np.empty((len(idx),) + self.fields[0].shape[1:], dtype=np.uint8)
        for s in np.unique(shard):
            m = shard == s
            local = idx[m] - self.offsets[s]
            order = np.argsort(local)
            got = self.fields[s][local[order]]
            tmp = np.empty_like(got)
            tmp[order] = got
            out[m] = tmp
        return torch.from_numpy(out), self.log10_theta[idx]
