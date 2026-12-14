#!/usr/bin/env bash
# Full step-2/3 pipeline for one model. Waits for the shared GPU first.
#
#   PY=/home/felix/venvs/rocm/bin/python bash scripts/run_pipeline.sh ai
#
# Env overrides: N_ACCEPT (default 200000), STEPS (100000), FREE_GB (6),
# MAX_BUSY (50), VRAM_FRAC (0.4), BANK (bank), RUN (runs/<model>_v1)
set -euo pipefail
MODEL=${1:-ai}
PY=${PY:-python}
N_ACCEPT=${N_ACCEPT:-200000}
STEPS=${STEPS:-100000}
FREE_GB=${FREE_GB:-6}
MAX_BUSY=${MAX_BUSY:-50}
VRAM_FRAC=${VRAM_FRAC:-0.4}
BANK=${BANK:-bank}
RUN=${RUN:-runs/${MODEL}_v1}
cd "$(dirname "$0")/.."
mkdir -p logs

echo "== waiting for GPU (>= ${FREE_GB} GB free, <= ${MAX_BUSY}% busy)"
$PY scripts/gpu_status.py --wait-free-gb "$FREE_GB" --max-busy "$MAX_BUSY" --poll 300

echo "== benchmark"
$PY scripts/benchmark.py --model "$MODEL" --max-vram-frac "$VRAM_FRAC" 2>&1 | tee logs/benchmark_${MODEL}.log

echo "== simulation bank (resumable)"
$PY scripts/make_bank.py --model "$MODEL" --n-accept "$N_ACCEPT" --out "$BANK" \
    --max-vram-frac "$VRAM_FRAC" 2>&1 | tee -a logs/bank_${MODEL}.log
$PY scripts/preview.py --bank "$BANK" --model "$MODEL" --out "$RUN/preview" | tee -a logs/bank_${MODEL}.log

echo "== train NPE (resumable)"
$PY scripts/train_npe.py --bank "$BANK" --model "$MODEL" --out "$RUN" --steps "$STEPS" \
    --amp --resume --max-vram-frac "$VRAM_FRAC" 2>&1 | tee -a logs/train_${MODEL}.log

echo "== calibration (SBC, TARP, coverage, recovery)"
$PY scripts/eval_calibration.py --run "$RUN" --bank "$BANK" --max-vram-frac "$VRAM_FRAC" \
    2>&1 | tee logs/calib_${MODEL}.log
echo "done: see $RUN/calibration.json, $RUN/*.png"
