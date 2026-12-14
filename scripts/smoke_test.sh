#!/usr/bin/env bash
# Tiny end-to-end run (CPU by default, ~4 min on 4 cores). Checks that every stage works.
#   PY=/home/felix/venvs/rocm/bin/python DEVICE=cpu bash scripts/smoke_test.sh
set -euo pipefail
PY=${PY:-python}
DEVICE=${DEVICE:-cpu}
T=${T:-/tmp/morpho_smoke}
cd "$(dirname "$0")/.."
rm -rf "$T"
$PY -m pytest -q tests
$PY scripts/make_bank.py --model as --n-accept 1500 --shard-size 500 --batch 256 --draw 1024 \
    --device "$DEVICE" --out "$T/bank"
$PY scripts/preview.py --bank "$T/bank" --model as --out "$T/preview"
$PY scripts/train_npe.py --bank "$T/bank" --model as --out "$T/run" --steps 300 --batch 64 \
    --val-every 100 --n-val 256 --enc-width 16 --flow-layers 4 --warmup 50 --device "$DEVICE"
$PY scripts/eval_calibration.py --run "$T/run" --bank "$T/bank" --n-obs 200 --n-post 200 --device "$DEVICE"
echo "smoke test OK ($T)"
