#!/bin/bash
set -euo pipefail
cd /content/v531-entry
archive=artifacts_archive/v53
# The verified local curation inputs and the signed entry receipt must already
# have been transferred into this same runtime before invoking the script.
python -m training.teacher_v53 --weights weights --source source/src/fashn_vton --archive "$archive" --batch 3
python -m training.distill_fashn_v53 --weights weights --source source/src/fashn_vton --archive "$archive"
