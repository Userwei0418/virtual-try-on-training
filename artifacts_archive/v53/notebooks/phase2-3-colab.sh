#!/bin/bash
set -euo pipefail
cd /content/v531-sweep
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1
archive=artifacts_archive/v53
python -u -m training.teacher_v53 --archive "$archive" --weights weights --source source/src/fashn_vton \
    2>&1 | tee "$archive/training_logs/v531-teacher-colab.log"
python -u -m training.distill_fashn_v53 --archive "$archive" --weights weights --source source/src/fashn_vton \
    2>&1 | tee "$archive/training_logs/v531-distill-colab.log"
