#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
STORAGE_ROOT="$(cd -- "$VEOMNI/../../../.." && pwd)"

export RUN="$STORAGE_ROOT/ckpts/qwen3_0_6b_base_compiled_sft_16k_uniform_seed42_n10000_2ep"
export EXPECTED_TENSOR_COUNT=311
export EXPECTED_PHYSICAL_NUMEL=751632384
export EXPECTED_TOTAL_BYTES=1503264768
export EXPECTED_HIDDEN_SIZE=1024
export EXPECTED_NUM_HIDDEN_LAYERS=28
export EXPECTED_VOCAB_SIZE=151936
export EXPECTED_STEPS_STRING="2500"
# A single space yields an empty Bash array while bypassing the generic
# script's default epoch-1/2 conversion list.  The trainer exports step 2500.
export CONVERT_STEPS_STRING=" "

exec "$VEOMNI/projects/compiled_sft/postprocess_qwen3_1_7b_hf.sh" "$@"
