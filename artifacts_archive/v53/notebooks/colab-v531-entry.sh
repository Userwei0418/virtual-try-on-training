#!/bin/bash
set -euo pipefail
cd /content/v531-entry
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1
mkdir -p artifacts_archive/v53/training_logs
python -m pip install -q einops safetensors huggingface_hub mediapipe onnxruntime-gpu scikit-image zstandard lpips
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
exec python -u -m training.evaluate_agnostic_v53 \
    --archive artifacts_archive/v53 --weights weights --source source/src/fashn_vton \
    --lora step1250.safetensors --batch 3
