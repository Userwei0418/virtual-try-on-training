#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

port=${2:-8769}
baseline=artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors
fast_adapter=artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors
baseline_sha=84c890a8b679a73ea87dd33d5563cca50b7e6b0e240716556ec94e8f10874816
fast_sha=f136a2933590b2c070cea50e6b3f4fd0567665d6a8a3b60a0067319eb6866a29
adapter=${3:-$baseline}
profile=${1:-serve}
expected_sha=
if [[ "$profile" == serve ]]; then
    if [[ $# -ge 3 ]]; then
        profile=candidate
    else
        profile=--fast-canvas
    fi
fi
local_settings=(--local-backend mlx --keyframe-steps 3 --prepare-local-on-start
    --garment-library data/garments_v60 --garment-matting .cache/v60/birefnet-lite.onnx
    --hybrid-official --mlx-cache-limit-mib 512)
case $profile in
    candidate)
        set -- "${local_settings[@]}" --fast-canvas
        ;;
    --fast-canvas|--update-400|--v6-fp16|--fp16|--v61-test|--v611-test|--v612-test|--v613-test)
        adapter=$fast_adapter
        expected_sha=$fast_sha
        if [[ "$profile" == --fast-canvas && -f engine/default_fast_adapter.json ]]; then
            selected=$(.venv/bin/python -c '
import json
import re
from pathlib import Path
config = json.loads(Path("engine/default_fast_adapter.json").read_text())
path, digest = config["adapter"], config["sha256"]
assert re.fullmatch(r"artifacts_archive/v70/m5-v70b-overnight/checkpoints/update-[0-9]{4}/ema.safetensors", path)
assert re.fullmatch(r"[0-9a-f]{64}", digest)
print(path, digest)
')
            read -r adapter expected_sha <<< "$selected"
        fi
        set -- "${local_settings[@]}" --fast-canvas --mlx-rope-scale 1.5
        if [[ "$profile" == --v61-test ]]; then
            set -- "$@" --keyframe-process --mlx-layout --mlx-compile --mlx-yield-blocks 4
            set -- "$@" --mlx-garment-cache .cache/v61/garment-tokens
        elif [[ "$profile" == --v611-test ]]; then
            set -- "$@" --keyframe-process --fast-tracking --mlx-int8 --mlx-layout --mlx-compile --mlx-yield-blocks "${VTON_MLX_YIELD_BLOCKS:-8}"
            set -- "$@" --mlx-garment-cache .cache/v61/garment-tokens
            set -- "$@" --mlx-detector-compute "${VTON_YOLOX_COMPUTE:-gpu}"
        elif [[ "$profile" == --v612-test ]]; then
            set -- "$@" --fast-tracking --mlx-int8 --mlx-layout --mlx-yield-blocks "${VTON_MLX_YIELD_BLOCKS:-2}"
            set -- "$@" --mlx-garment-cache .cache/v61/garment-tokens --mlx-detector-compute gpu
            if [[ "${VTON_KEYFRAME_PROCESS:-0}" == 1 ]]; then
                set -- "$@" --keyframe-process
            fi
            if [[ "${VTON_PARSER_UTILITY:-0}" == 1 ]]; then
                set -- "$@" --parser-utility
            fi
        elif [[ "$profile" == --fast-canvas || "$profile" == --update-400 || "$profile" == --v613-test ]]; then
            yield_blocks=4
            if [[ "$profile" == --v613-test ]]; then
                yield_blocks=${VTON_MLX_YIELD_BLOCKS:-4}
            fi
            set -- "$@" --fast-tracking --pipelined-tracking --mlx-int8 --mlx-layout
            set -- "$@" --mlx-yield-blocks "$yield_blocks" --mlx-yield-sleep-ms 1
            set -- "$@" --mlx-garment-cache .cache/v61/garment-tokens --mlx-detector-compute gpu
            set -- "$@" --mlx-cache-limit-mib 128
            if [[ "$profile" != --v613-test ]]; then
                set -- "$@" --experience-v70
            elif [[ "${VTON_TRACKING_ALPHA16:-0}" == 1 ]]; then
                set -- "$@" --tracking-alpha16
            fi
        fi
        ;;
    --native)
        adapter=$baseline
        expected_sha=$baseline_sha
        set -- "${local_settings[@]}"
        ;;
    --rollback)
        adapter=$baseline
        expected_sha=$baseline_sha
        set -- "${local_settings[@]}" --fast-canvas
        ;;
    rollback)
        adapter=$baseline
        expected_sha=$baseline_sha
        set --
        ;;
    *)
        printf '%s\n' 'Usage: engine/run_local_tryon.sh [serve|candidate|--fast-canvas|--update-400|--v6-fp16|--fp16|--v61-test|--v611-test|--v612-test|--v613-test|--native|--rollback|rollback] [port] [adapter]' >&2
        exit 2
        ;;
esac

if ! test -s "$adapter"; then
    printf 'Adapter unavailable: %s\n' "$adapter" >&2
    exit 1
fi
if [[ -n "$expected_sha" ]]; then
    read -r actual_sha _ < <(shasum -a 256 "$adapter")
    if [[ "$actual_sha" != "$expected_sha" ]]; then
        printf 'Unexpected adapter checksum: %s\n' "$adapter" >&2
        exit 1
    fi
fi
exec .venv/bin/python -u -m engine.realtime_v30 --port "$port" --livemirror-standalone --lora "$adapter" "$@"
