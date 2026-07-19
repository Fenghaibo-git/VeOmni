#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
STORAGE_ROOT="$(cd -- "$VEOMNI/../../../.." && pwd)"
PYTHON="${PYTHON:-python}"
if ! command -v -- "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    exit 2
fi
PYTHON="$(command -v -- "$PYTHON")"
OUTPUT="$STORAGE_ROOT/ckpts/qwen3_0_6b_base_compiled_sft_16k_sampled_seed42_n20661"
CONFIG="$VEOMNI/projects/compiled_sft/configs/qwen3_0_6b_base_16k_sampled_n20661.yaml"

mkdir -p "$OUTPUT/torchrun"
cd "$VEOMNI"

export PYTHONPATH="$VEOMNI${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export NCCL_DEBUG=WARN
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

exec "$PYTHON" -m torch.distributed.run \
  --standalone \
  --nproc-per-node=8 \
  --log-dir "$OUTPUT/torchrun" \
  --redirects 3 \
  tasks/train_compiled_sft.py \
  "$CONFIG"
