#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

port=${2:-8769}
adapter=artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors
case ${1:-serve} in
    serve)
        set -- --local-backend mlx --fast-canvas --keyframe-steps 3 --prepare-local-on-start \
            --garment-library data/garments_v60 --garment-matting .cache/v60/birefnet-lite.onnx
        ;;
    rollback)
        set --
        ;;
    *)
        printf '%s\n' 'Usage: engine/run_local_tryon.sh [serve|rollback] [port]' >&2
        exit 2
        ;;
esac

exec .venv/bin/python -u -m engine.realtime_v30 --port "$port" --livemirror-standalone --lora "$adapter" "$@"
