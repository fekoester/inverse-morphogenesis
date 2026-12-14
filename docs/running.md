# Running the pipeline

All scripts take `--help`. Outputs go to `bank/`, `runs/`, `logs/` and `out/`.
These directories are git-ignored.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # torch, numpy, pytest
pytest -q                         # 6 tests, ~15 s on CPU
```

Tested with torch 2.15 (CPU) and torch 2.13 + ROCm 7.1 (RX 7800 XT). On ROCm,
PyTorch exposes the GPU as `cuda`, so `--device cuda` works on both vendors.

## Quick end-to-end check (CPU, ~4 min)

```bash
bash scripts/smoke_test.sh                     # PY=... DEVICE=... to override
```

The smoke test runs the tests, then the stages in order:
- a 1.5k bank;
- a preview;
- 300 NPE steps;
- calibration.

## Full run on a shared GPU

```bash
python scripts/gpu_status.py                   # worst of 5 readings: busy %, free VRAM
PY=python bash scripts/run_pipeline.sh ai      # wait for GPU -> benchmark -> bank -> preview -> train -> calibrate
PY=python bash scripts/run_pipeline.sh as
```

`run_pipeline.sh` waits until two conditions hold:
- at least `FREE_GB` (default 6) of VRAM is free;
- the GPU is at most `MAX_BUSY` (default 50)% busy.

Each job caps itself at `VRAM_FRAC` (default 0.4) of VRAM via
`torch.cuda.set_per_process_memory_fraction`. Bank generation and training
resume where they stopped (`--resume`).

## Bank on CPU (while the GPU is busy)

```bash
HIP_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 nice -n 10 \
  python scripts/make_bank.py --model ai --device cpu --batch 512 --draw 4096 --n-accept 100000 --out bank
```

The bank is written in shards of 10k. Every prior draw is logged with its stability regime, including rejected draws.
Measured speeds:
- 8 threads: about 50 accepted/s for AI (acceptance 0.36);
- 4 cores: about 140 simulations/s.

Disk use: 128 × 256 bytes per sample, so 100k samples ≈ 3.3 GB per model.

## Scripts

| Script | Purpose |
|---|---|
| `make_bank.py` | simulate prior draws and keep patterned ones (uint8 fields + metadata) |
| `preview.py` | mosaics of bank fields and rendered images |
| `train_npe.py` | NPE training (AdamW, cosine schedule, optional bf16 encoder) |
| `eval_calibration.py` | SBC, TARP, coverage, recovery, posterior correlations → `calibration.json` + PNGs |
| `benchmark.py` | simulator, renderer and training-step throughput |
| `gpu_status.py` | GPU load via `rocm-smi`, or `nvidia-smi` |
| `probe_priors.py` | stiffness, regime counts and acceptance over the prior box |
| `make_figures.py` | regenerate `docs/figures/` |
