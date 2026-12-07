#!/bin/bash
set -euo pipefail
cd /content/v52-ab
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1
mkdir -p artifacts_archive/v52/training_logs
python -u - <<'PY'
from pathlib import Path
from training.kaggle_teacher_v31 import setup_assets
weights, source = setup_assets(Path.cwd())
print(f"Verified base assets at {weights} and pinned source at {source}", flush=True)
PY
for attempt in $(seq 1 90); do
    test ! -s step1250.safetensors || break
    sleep 2
done
test -s step1250.safetensors
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
exec python -u -m training.evaluate_agnostic_v52 \
    --archive artifacts_archive/v52 --weights weights --source source/src/fashn_vton \
    --lora step1250.safetensors --batch 2
