#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
STORAGE_ROOT="$(cd -- "$VEOMNI/../../../.." && pwd)"

export RUN="$STORAGE_ROOT/ckpts/qwen3_1_7b_compiled_sft_16k_target400m_seed42_n95240"
export EXPECTED_TENSOR_COUNT=311
export EXPECTED_PHYSICAL_NUMEL=2031739904
export EXPECTED_TOTAL_BYTES=4063479808
export EXPECTED_HIDDEN_SIZE=2048
export EXPECTED_NUM_HIDDEN_LAYERS=28
export EXPECTED_VOCAB_SIZE=151936
export EXPECTED_STEPS_STRING="11905 23810 35715"
export CONVERT_STEPS_STRING="11905 23810"

exec "$VEOMNI/projects/compiled_sft/postprocess_qwen3_1_7b_hf.sh" "$@"
