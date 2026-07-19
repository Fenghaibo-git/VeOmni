#!/usr/bin/env bash
# Convert the epoch-1/2 Qwen3-1.7B DCP checkpoints to Hugging Face format and
# validate all three epoch checkpoints.  Epoch 3 is produced by the trainer.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
STORAGE_ROOT="$(cd -- "$VEOMNI/../../../.." && pwd)"

RUN="${RUN:-$STORAGE_ROOT/ckpts/qwen3_1_7b_compiled_sft_16k_sampled}"
PY="${PY:-python}"
EXPECTED_WORLD_SIZE="${EXPECTED_WORLD_SIZE:-8}"
SHARD_SIZE="${SHARD_SIZE:-2000000000}"
CHECK_ONLY=0

EXPECTED_TENSOR_COUNT="${EXPECTED_TENSOR_COUNT:-311}"
EXPECTED_PHYSICAL_NUMEL="${EXPECTED_PHYSICAL_NUMEL:-2031739904}"
EXPECTED_TOTAL_BYTES="${EXPECTED_TOTAL_BYTES:-4063479808}"
EXPECTED_HIDDEN_SIZE="${EXPECTED_HIDDEN_SIZE:-2048}"
EXPECTED_NUM_HIDDEN_LAYERS="${EXPECTED_NUM_HIDDEN_LAYERS:-28}"
EXPECTED_VOCAB_SIZE="${EXPECTED_VOCAB_SIZE:-151936}"
read -r -a EXPECTED_STEPS <<< "${EXPECTED_STEPS_STRING:-2582 5164 7746}"
read -r -a CONVERT_STEPS <<< "${CONVERT_STEPS_STRING:-2582 5164}"
FINAL_STEP="${EXPECTED_STEPS[${#EXPECTED_STEPS[@]}-1]}"

usage() {
    cat <<EOF
用法：
  $(basename "$0") [--check-only] [--run DIR] [--python PYTHON]

默认流程：
  1. 只读检查 EXPECTED_STEPS_STRING 指定的 DCP 完整性和实际 global_step；
  2. 确认最后一个 step 的 hf_ckpt（epoch 3 自动导出）完整；
  3. 用官方 scripts/merge_dcp_to_hf.py 以 CPU/full 模式转换 epoch 1/2；
  4. 顺序加载三个 HF checkpoint，检查 missing/unexpected/mismatched keys。

选项：
  --check-only          只做训练完成前置检查，不转换、不写入
  --run DIR             覆盖 run 目录（默认：$RUN）
  --python PYTHON       覆盖 Python（默认：$PY）
  --expected-world-size N
                        extra_state rank 数（默认：$EXPECTED_WORLD_SIZE）
  -h, --help            显示帮助

环境变量 RUN、PY、EXPECTED_WORLD_SIZE、SHARD_SIZE 也可覆盖相应默认值。
脚本不会删除或覆盖已有 hf_ckpt；若已有目录，会先严格验收后复用。
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

while (($#)); do
    case "$1" in
        --check-only)
            CHECK_ONLY=1
            shift
            ;;
        --run)
            (($# >= 2)) || die "--run 缺少参数"
            RUN="$2"
            shift 2
            ;;
        --python)
            (($# >= 2)) || die "--python 缺少参数"
            PY="$2"
            shift 2
            ;;
        --expected-world-size)
            (($# >= 2)) || die "--expected-world-size 缺少参数"
            EXPECTED_WORLD_SIZE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "未知参数：$1（使用 --help 查看用法）"
            ;;
    esac
done

[[ "$EXPECTED_WORLD_SIZE" =~ ^[1-9][0-9]*$ ]] || die "EXPECTED_WORLD_SIZE 必须是正整数"
[[ "$SHARD_SIZE" =~ ^[1-9][0-9]*$ ]] || die "SHARD_SIZE 必须是正整数"
command -v -- "$PY" >/dev/null 2>&1 || die "Python 不存在或不可执行：$PY"
PY="$(command -v -- "$PY")"
[[ -d "$RUN" ]] || die "run 目录不存在：$RUN"
[[ -f "$VEOMNI/scripts/merge_dcp_to_hf.py" ]] || die "找不到官方转换器"
[[ -s "$RUN/model_assets/config.json" ]] || die "缺少 model_assets/config.json"
[[ -s "$RUN/model_assets/tokenizer.json" ]] || die "缺少 model_assets/tokenizer.json"

export PYTHONPATH="$VEOMNI${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

check_dcp() {
    local step="$1"
    local checkpoint="$RUN/checkpoints/global_step_${step}"

    "$PY" - "$checkpoint" "$step" "$EXPECTED_WORLD_SIZE" "$EXPECTED_TENSOR_COUNT" <<'PY'
import sys
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader

checkpoint = Path(sys.argv[1]).resolve()
expected_step = int(sys.argv[2])
world_size = int(sys.argv[3])
expected_model_tensors = int(sys.argv[4])

metadata_path = checkpoint / ".metadata"
if not checkpoint.is_dir():
    raise SystemExit(f"DCP directory missing: {checkpoint}")
if not metadata_path.is_file() or metadata_path.stat().st_size == 0:
    raise SystemExit(f"DCP metadata missing/empty: {metadata_path}")

metadata = FileSystemReader(str(checkpoint)).read_metadata()
state_metadata = metadata.state_dict_metadata
storage_data = metadata.storage_data
if not state_metadata:
    raise SystemExit(f"DCP contains no state metadata: {checkpoint}")
if not storage_data:
    raise SystemExit(f"DCP contains no storage records: {checkpoint}")

model_keys = [key for key in state_metadata if key.startswith("model.")]
if len(model_keys) != expected_model_tensors:
    raise SystemExit(
        f"Unexpected model tensor count in {checkpoint}: "
        f"expected {expected_model_tensors}, got {len(model_keys)}"
    )

# A .metadata file can exist before all referenced writes are durable.  Verify
# every recorded byte range, rather than merely counting *.distcp files.
required_end_by_file = {}
for storage_info in storage_data.values():
    relative_path = Path(storage_info.relative_path)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise SystemExit(f"Unsafe DCP storage path: {relative_path}")
    offset = int(storage_info.offset)
    length = int(storage_info.length)
    if offset < 0 or length <= 0:
        raise SystemExit(
            f"Invalid storage range: {relative_path}, offset={offset}, length={length}"
        )
    required_end_by_file[relative_path] = max(
        required_end_by_file.get(relative_path, 0), offset + length
    )

for relative_path, required_end in required_end_by_file.items():
    storage_path = checkpoint / relative_path
    if not storage_path.is_file():
        raise SystemExit(f"Referenced DCP shard missing: {storage_path}")
    actual_size = storage_path.stat().st_size
    if actual_size < required_end:
        raise SystemExit(
            f"Truncated DCP shard: {storage_path}, size={actual_size}, "
            f"metadata requires at least {required_end}"
        )

for rank in range(world_size):
    extra_path = checkpoint / "extra_state" / f"extra_state_rank_{rank}.pt"
    if not extra_path.is_file() or extra_path.stat().st_size == 0:
        raise SystemExit(f"Missing/empty extra state: {extra_path}")
    extra_state = torch.load(extra_path, map_location="cpu", weights_only=False)
    actual_step = extra_state.get("global_step")
    if actual_step != expected_step:
        raise SystemExit(
            f"global_step mismatch in {extra_path}: expected {expected_step}, got {actual_step}"
        )

print(
    f"DCP OK: global_step={expected_step}, model_tensors={len(model_keys)}, "
    f"state_entries={len(state_metadata)}, storage_files={len(required_end_by_file)}, "
    f"extra_state_ranks={world_size}"
)
PY
}

check_hf_structure() {
    local step="$1"
    local hf_dir="${2:-$RUN/checkpoints/global_step_${step}/hf_ckpt}"

    "$PY" - "$hf_dir" "$step" "$EXPECTED_TENSOR_COUNT" \
        "$EXPECTED_PHYSICAL_NUMEL" "$EXPECTED_TOTAL_BYTES" \
        "$EXPECTED_HIDDEN_SIZE" "$EXPECTED_NUM_HIDDEN_LAYERS" \
        "$EXPECTED_VOCAB_SIZE" <<'PY'
import json
import math
import sys
from pathlib import Path

from safetensors import safe_open

hf_dir = Path(sys.argv[1]).resolve()
step = int(sys.argv[2])
expected_tensors = int(sys.argv[3])
expected_numel = int(sys.argv[4])
expected_bytes = int(sys.argv[5])
expected_hidden_size = int(sys.argv[6])
expected_num_hidden_layers = int(sys.argv[7])
expected_vocab_size = int(sys.argv[8])

if not hf_dir.is_dir():
    raise SystemExit(f"HF directory missing: {hf_dir}")
config_path = hf_dir / "config.json"
if not config_path.is_file():
    raise SystemExit(f"HF config missing: {config_path}")

config = json.loads(config_path.read_text(encoding="utf-8"))
expected_config = {
    "model_type": "qwen3",
    "hidden_size": expected_hidden_size,
    "num_hidden_layers": expected_num_hidden_layers,
    "vocab_size": expected_vocab_size,
}
for key, expected in expected_config.items():
    actual = config.get(key)
    if actual != expected:
        raise SystemExit(
            f"Unexpected {key} in {config_path}: expected {expected!r}, got {actual!r}"
        )

index_path = hf_dir / "model.safetensors.index.json"
if index_path.is_file():
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map", {})
    if len(weight_map) != expected_tensors:
        raise SystemExit(
            f"Unexpected index tensor count in {index_path}: "
            f"expected {expected_tensors}, got {len(weight_map)}"
        )
    weight_files = sorted(set(weight_map.values()))
    index_total_size = index.get("metadata", {}).get("total_size")
    if index_total_size is not None and index_total_size != expected_bytes:
        raise SystemExit(
            f"Unexpected index total_size: expected {expected_bytes}, got {index_total_size}"
        )
else:
    single_file = hf_dir / "model.safetensors"
    if not single_file.is_file():
        raise SystemExit(
            f"Neither model.safetensors nor model.safetensors.index.json exists in {hf_dir}"
        )
    weight_files = [single_file.name]

seen = set()
physical_numel = 0
dtypes = set()
for filename in weight_files:
    path = hf_dir / filename
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"HF weight file missing/empty: {path}")
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key in seen:
                raise SystemExit(f"Duplicate HF tensor key: {key}")
            seen.add(key)
            tensor_slice = handle.get_slice(key)
            physical_numel += math.prod(tensor_slice.get_shape())
            dtypes.add(tensor_slice.get_dtype())

if len(seen) != expected_tensors:
    raise SystemExit(
        f"Unexpected HF tensor count at step {step}: expected {expected_tensors}, got {len(seen)}"
    )
if physical_numel != expected_numel:
    raise SystemExit(
        f"Unexpected physical numel at step {step}: expected {expected_numel}, got {physical_numel}"
    )
if dtypes != {"BF16"}:
    raise SystemExit(f"Unexpected HF dtypes at step {step}: {sorted(dtypes)}")

print(
    f"HF structure OK: global_step={step}, files={len(weight_files)}, "
    f"tensors={len(seen)}, physical_numel={physical_numel}, dtype=BF16"
)
PY
}

check_hf_load() {
    local step="$1"
    local hf_dir="$RUN/checkpoints/global_step_${step}/hf_ckpt"

    "$PY" - "$hf_dir" "$step" <<'PY'
import gc
import sys

from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1]
step = int(sys.argv[2])

tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
model, loading_info = AutoModelForCausalLM.from_pretrained(
    path,
    local_files_only=True,
    dtype="auto",
    low_cpu_mem_usage=True,
    output_loading_info=True,
)

problems = {
    key: loading_info.get(key, [])
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    if loading_info.get(key)
}
if problems:
    raise SystemExit(f"Transformers loading errors for step {step}: {problems}")
if type(model).__name__ != "Qwen3ForCausalLM":
    raise SystemExit(f"Unexpected model class: {type(model).__name__}")

print(
    f"AutoModel OK: global_step={step}, model={type(model).__name__}, "
    f"tokenizer={type(tokenizer).__name__}, parameters={model.num_parameters()}"
)
del model, tokenizer
gc.collect()
PY
}

echo "[1/4] 检查三个 epoch 的 DCP（全程只读）"
for step in "${EXPECTED_STEPS[@]}"; do
    check_dcp "$step"
done

echo "[2/4] 检查 epoch 3 自动导出的 HF checkpoint（训练完成门槛）"
check_hf_structure "$FINAL_STEP"

if ((CHECK_ONLY)); then
    echo "CHECK_ONLY 完成：三个 DCP 与 epoch 3 HF 均完整；未写入任何文件。"
    exit 0
fi

echo "[3/4] 转换 epoch 1/2（CPU、官方转换器、full mode）"
for step in "${CONVERT_STEPS[@]}"; do
    checkpoint="$RUN/checkpoints/global_step_${step}"
    output="$checkpoint/hf_ckpt"
    if [[ -e "$output" ]]; then
        [[ -d "$output" ]] || die "HF 输出路径已存在但不是目录：$output"
        echo "已有 $output；不覆盖，先验收后复用。"
        check_hf_structure "$step"
        continue
    fi

    staging="$checkpoint/hf_ckpt.converting.$$"
    [[ ! -e "$staging" ]] || die "临时输出已存在，请人工检查并改名：$staging"

    "$PY" "$VEOMNI/scripts/merge_dcp_to_hf.py" \
        --load-dir "$checkpoint" \
        --save-dir "$staging" \
        --model-assets-dir "$RUN/model_assets" \
        --shard-size "$SHARD_SIZE" \
        --mode full

    # Validate the staged output before making hf_ckpt visible to evaluators.
    check_hf_structure "$step" "$staging"
    mv -T -- "$staging" "$output"
    check_hf_structure "$step"
done

echo "[4/4] 逐个执行 HF 结构与 AutoModel/AutoTokenizer 加载验收"
for step in "${EXPECTED_STEPS[@]}"; do
    check_hf_structure "$step"
    check_hf_load "$step"
done

echo "全部完成：epoch 1/2 已转换，epoch 1/2/3 均通过 HF 验收。"
