#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

port=${2:-8769}
baseline=artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors
adapter=${3:-$baseline}
profile=${1:-serve}
case $profile in
    serve|candidate)
        set -- --local-backend mlx --fast-canvas --keyframe-steps 3 --prepare-local-on-start \
            --garment-library data/garments_v60 --garment-matting .cache/v60/birefnet-lite.onnx \
            --hybrid-official --mlx-cache-limit-mib 512
        ;;
    rollback)
        adapter=$baseline
        set --
        ;;
    *)
        printf '%s\n' 'Usage: engine/run_local_tryon.sh [serve|candidate|rollback] [port] [adapter]' >&2
        exit 2
        ;;
esac

test -s "$adapter"
exec .venv/bin/python -u -m engine.realtime_v30 --port "$port" --livemirror-standalone --lora "$adapter" "$@"
