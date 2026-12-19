#!/usr/bin/env bash
# Usage: ./scripts/train.sh [OPTIONS] [MODEL ...]
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
    python_bin="$PYTHON"
elif [[ -x "$repo_root/.venv/bin/python" ]]; then
    python_bin="$repo_root/.venv/bin/python"
elif command -v python >/dev/null 2>&1; then
    python_bin="python"
elif command -v python3 >/dev/null 2>&1; then
    python_bin="python3"
else
    echo "Error: Python interpreter not found. Set PYTHON=/path/to/python." >&2
    exit 1
fi

usage() {
    cat <<'EOF'
Usage: ./scripts/train.sh [OPTIONS] [MODEL ...]

Check epoch progress, train (skipping models that already reached target epochs),
and evaluate all configured models.

Options:
  --dry-run                Show train progress and planned evaluation without running
  --skip-eval              Run training only (skip evaluation)
  --eval-only              Run evaluation only (skip training)
  --device DEVICE          Override device (e.g. cpu, cuda, mps)
  --epochs N               Override total target epochs per model
  --dataset-config PATH    Override dataset config YAML
  --split val|test         Evaluation split (default: val)
  --tracker NAME           Tracker for evaluation (default: bytetrack)
  --frames-per-video N     Limit frames per video during evaluation
  --speed-gt PATH          Measured speed GT CSV for evaluation
  --camera-dir PATH        Camera configs directory for evaluation
  -h, --help               Show this help message

Models:
  Default: all configured training runs.
  Use "yolo" for the six YOLO variants (yolov5nu yolov8n yolov8s yolov9t yolov10n yolo11n).
EOF
}

dry_run=false
skip_eval=false
eval_only=false
device=""
epochs=""
dataset_config=""
split=""
tracker=""
frames_per_video=""
speed_gt=""
camera_dir=""
models=()

require_arg() {
    if (( $# < 2 )) || [[ -z "$2" ]]; then
        echo "Error: $1 requires a value." >&2
        exit 2
    fi
}

while (( $# > 0 )); do
    case "$1" in
        -h|--help)
            usage
            exit 0 ;;
        --dry-run)
            dry_run=true
            shift ;;
        --skip-eval)
            skip_eval=true
            shift ;;
        --eval-only)
            eval_only=true
            shift ;;
        --device)
            require_arg "$@"
            device="$2"
            shift 2 ;;
        --epochs)
            require_arg "$@"
            epochs="$2"
            shift 2 ;;
        --dataset-config)
            require_arg "$@"
            dataset_config="$2"
            shift 2 ;;
        --split)
            require_arg "$@"
            split="$2"
            shift 2 ;;
        --tracker)
            require_arg "$@"
            tracker="$2"
            shift 2 ;;
        --frames-per-video)
            require_arg "$@"
            frames_per_video="$2"
            shift 2 ;;
        --speed-gt)
            require_arg "$@"
            speed_gt="$2"
            shift 2 ;;
        --camera-dir)
            require_arg "$@"
            camera_dir="$2"
            shift 2 ;;
        --)
            shift
            while (( $# > 0 )); do
                models+=("$1")
                shift
            done ;;
        -*)
            echo "Error: Unknown option: $1" >&2
            usage >&2
            exit 2 ;;
        *)
            models+=("$1")
            shift ;;
    esac
done

if [[ "$skip_eval" == true && "$eval_only" == true ]]; then
    echo "Error: --skip-eval and --eval-only cannot be used together." >&2
    exit 2
fi

if (( ${#models[@]} == 0 )); then
    train_models=(all)
else
    train_models=("${models[@]}")
fi

has_all=false
for m in "${train_models[@]}"; do
    if [[ "$m" == "all" ]]; then
        has_all=true
        break
    fi
done

if [[ "$eval_only" != true ]]; then
    train_cmd=("$python_bin" "$script_dir/train.py" --models "${train_models[@]}")
    [[ "$dry_run" == true ]] && train_cmd+=(--dry-run)
    [[ -n "$device" ]] && train_cmd+=(--device "$device")
    [[ -n "$epochs" ]] && train_cmd+=(--epochs "$epochs")
    [[ -n "$dataset_config" ]] && train_cmd+=(--dataset-config "$dataset_config")
    "${train_cmd[@]}"
fi

if [[ "$skip_eval" != true ]]; then
    eval_cmd=("$python_bin" "$script_dir/evaluate_all_detectors.py")
    if [[ "$has_all" != true ]]; then
        eval_cmd+=(--models "${train_models[@]}")
    fi
    [[ -n "$split" ]] && eval_cmd+=(--split "$split")
    [[ -n "$tracker" ]] && eval_cmd+=(--tracker "$tracker")
    [[ -n "$device" ]] && eval_cmd+=(--device "$device")
    [[ -n "$dataset_config" ]] && eval_cmd+=(--dataset-config "$dataset_config")
    [[ -n "$frames_per_video" ]] && eval_cmd+=(--frames-per-video "$frames_per_video")
    [[ -n "$speed_gt" ]] && eval_cmd+=(--speed-gt "$speed_gt")
    [[ -n "$camera_dir" ]] && eval_cmd+=(--camera-dir "$camera_dir")

    if [[ "$dry_run" == true ]]; then
        echo "[DRY-RUN] Evaluation command: ${eval_cmd[*]}"
    else
        "${eval_cmd[@]}"
    fi
fi
