#!/usr/bin/env bash
# Train Qwen3-0.6B-Base for exactly two epochs on the 10,000-record sample,
# save only epoch 2, verify its DCP/HF export, and evaluate only epoch 2.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
ROOT="$(cd -- "$VEOMNI/.." && pwd)"
WORKSPACE_ROOT="$(cd -- "$ROOT/../.." && pwd)"
STORAGE_ROOT="$(cd -- "$WORKSPACE_ROOT/.." && pwd)"
OPENCOMPASS="$WORKSPACE_ROOT/code/eval/opencompass"
PY="${PY:-python}"
RUN="$STORAGE_ROOT/ckpts/qwen3_0_6b_base_compiled_sft_16k_uniform_seed42_n10000_2ep"
TRAIN_LAUNCHER="$VEOMNI/projects/compiled_sft/run_qwen3_0_6b_base_16k_n10000_2ep.sh"
POSTPROCESS="$VEOMNI/projects/compiled_sft/postprocess_qwen3_0_6b_base_n10000_2ep_hf.sh"
VERIFY="$VEOMNI/projects/compiled_sft/verify_dcp_hf_bitexact.py"
EVAL_LAUNCHER="$ROOT/eval_configs/opencompass/run_qwen3_0_6b_baseinit_n10000_epoch2_ruler16k.sh"
AUDITOR="$ROOT/eval_configs/opencompass/audit_qwen3_0_6b_baseinit_n10000_epoch2_ruler16k.py"
INPUT_LOCK="$ROOT/eval_configs/opencompass/lock_qwen3_0_6b_baseinit_n10000_epoch2_eval_inputs.py"
EVAL_WORK="$ROOT/eval_outputs/qwen3_0_6b_baseinit_n10000_epoch2_ruler16k"
REPORT_ROOT="$ROOT/eval_reports/qwen3_0_6b_baseinit_n10000_epoch2_ruler16k"

FINAL_STEP=2500
RUN_ID="ruler16k_baseinit_n10000_epoch2_2gpu_$(date +%Y%m%d_%H%M%S)"
SKIP_TRAIN=0
SKIP_EVAL=0
GPU_WAIT_TIMEOUT_SECONDS="${GPU_WAIT_TIMEOUT_SECONDS:-3600}"
GPU_WAIT_POLL_SECONDS="${GPU_WAIT_POLL_SECONDS:-30}"
GPU_IDLE_MEMORY_MIB="${GPU_IDLE_MEMORY_MIB:-1024}"
GPU_IDLE_UTILIZATION_PERCENT="${GPU_IDLE_UTILIZATION_PERCENT:-5}"
GPU_IDLE_CONFIRMATIONS="${GPU_IDLE_CONFIRMATIONS:-2}"

usage() {
    cat <<EOF
用法：
  $(basename "$0") [--run-id ID] [--skip-train] [--skip-eval]

默认完整流程：
  1. 等待 8 张 GPU 连续两次确认空闲；
  2. 用 10,000 条 seed-42 均匀样本训练 Qwen3-0.6B-Base 两个 epoch；
  3. 严格确认只生成 step 2500，且 DCP 与 HF 权重 bit-exact；
  4. 锁定评测输入并执行 OpenCompass infer/eval dry-run；
  5. 只用两张 GPU 评测 epoch 2 的 RULER-16K；
  6. 审计 26 个预测分片、1,300 条预测、13 个子集结果和总分。

选项：
  --run-id ID     指定 OpenCompass run ID；默认带启动时间戳
  --skip-train    复用已经正常结束且仅含 step 2500 的本实验训练输出
  --skip-eval     完成训练与 DCP/HF 验证后停止
  -h, --help      显示帮助
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

log() {
    echo "[$(date '+%F %T %Z')] $*"
}

require_positive_integer() {
    local name="$1"
    local value="$2"
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "$name 必须是正整数，实际为：$value"
}

while (($#)); do
    case "$1" in
        --run-id)
            (($# >= 2)) || die "--run-id 缺少参数"
            RUN_ID="$2"
            shift 2
            ;;
        --skip-train)
            SKIP_TRAIN=1
            shift
            ;;
        --skip-eval)
            SKIP_EVAL=1
            shift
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

[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || \
    die "run ID 必须以字母或数字开头，且只能包含字母、数字、点、下划线和短横线"
require_positive_integer GPU_WAIT_TIMEOUT_SECONDS "$GPU_WAIT_TIMEOUT_SECONDS"
require_positive_integer GPU_WAIT_POLL_SECONDS "$GPU_WAIT_POLL_SECONDS"
require_positive_integer GPU_IDLE_MEMORY_MIB "$GPU_IDLE_MEMORY_MIB"
require_positive_integer GPU_IDLE_UTILIZATION_PERCENT "$GPU_IDLE_UTILIZATION_PERCENT"
require_positive_integer GPU_IDLE_CONFIRMATIONS "$GPU_IDLE_CONFIRMATIONS"

[[ -x "$TRAIN_LAUNCHER" ]] || die "训练启动器不存在或不可执行：$TRAIN_LAUNCHER"
[[ -x "$POSTPROCESS" ]] || die "HF 后处理脚本不存在或不可执行：$POSTPROCESS"
[[ -f "$VERIFY" ]] || die "bit-exact 验证脚本不存在：$VERIFY"
[[ -x "$EVAL_LAUNCHER" ]] || die "评测启动器不存在或不可执行：$EVAL_LAUNCHER"
[[ -f "$AUDITOR" ]] || die "评测审计脚本不存在：$AUDITOR"
[[ -f "$INPUT_LOCK" ]] || die "评测输入锁脚本不存在：$INPUT_LOCK"
command -v -- "$PY" >/dev/null 2>&1 || die "Python 不存在或不可执行：$PY"
PY="$(command -v -- "$PY")"
[[ -f "$OPENCOMPASS/run.py" ]] || die "OpenCompass 入口不存在：$OPENCOMPASS/run.py"
[[ -s "$STORAGE_ROOT/models/Qwen3-0.6B-Base/model.safetensors" ]] || \
    die "Base 权重不存在"
[[ -s "$ROOT/sampled_data/qwen3_general_16k_uniform_seed42_n10000/data.bin" ]] || \
    die "10,000 条训练数据不存在"
command -v flock >/dev/null 2>&1 || die "缺少 flock 命令"
command -v setsid >/dev/null 2>&1 || die "缺少 setsid 命令"
command -v nvidia-smi >/dev/null 2>&1 || die "缺少 nvidia-smi 命令"

if ((SKIP_TRAIN == 0)) && [[ -e "$RUN" ]]; then
    die "正式训练输出已存在，为防止混写不会覆盖：$RUN"
fi
if ((SKIP_TRAIN)) && [[ ! -d "$RUN" ]]; then
    die "--skip-train 指定的训练输出不存在：$RUN"
fi

REPORT_DIR="$REPORT_ROOT/$RUN_ID"
[[ ! -e "$REPORT_DIR" ]] || die "run ID 的报告目录已经存在：$REPORT_DIR"
[[ ! -e "$EVAL_WORK/$RUN_ID" ]] || die "run ID 的 OpenCompass 输出已经存在：$EVAL_WORK/$RUN_ID"
mkdir -p "$REPORT_DIR/verification"

# One pipeline at a time for this exact training/evaluation target.
exec 9>"$STORAGE_ROOT/ckpts/.locks/.qwen3_0_6b_baseinit_n10000_2ep_pipeline.lock"
flock -n 9 || die "另一个 Base-init n10000 两轮流水线正在运行"

export PYTHONPATH="$VEOMNI:$ROOT/eval_compat:$OPENCOMPASS${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZER_MODEL="$STORAGE_ROOT/models/Qwen3-0.6B-Base"
export COMPASS_DATA_CACHE="$OPENCOMPASS"

ACTIVE_CHILD_PID=""

cleanup_active_child() {
    local attempt
    local pid="$ACTIVE_CHILD_PID"
    [[ -n "$pid" ]] || return 0
    trap - INT TERM EXIT
    kill -TERM -- "-$pid" 2>/dev/null || true
    for attempt in {1..10}; do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 1
    done
    if kill -0 -- "-$pid" 2>/dev/null; then
        kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
    ACTIVE_CHILD_PID=""
}

run_logged() {
    local logfile="$1"
    local status
    shift
    setsid --wait /bin/bash -o pipefail -c '
        logfile=$1
        shift
        "$@" 2>&1 | tee "$logfile"
    ' run_logged "$logfile" "$@" &
    ACTIVE_CHILD_PID="$!"
    if wait "$ACTIVE_CHILD_PID"; then
        status=0
    else
        status=$?
    fi
    ACTIVE_CHILD_PID=""
    return "$status"
}

trap 'cleanup_active_child; exit 130' INT
trap 'cleanup_active_child; exit 143' TERM
trap cleanup_active_child EXIT

latest_rank0_stdout() {
    find "$RUN/torchrun" -type f -path '*/attempt_*/0/stdout.log' \
        -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr \
        | sed -n '1s/^[^ ]* //p'
}

normal_exit_seen() {
    local rank0_log
    rank0_log="$(latest_rank0_stdout)"
    [[ -n "$rank0_log" && -s "$rank0_log" ]] || return 1
    grep -qF \
        'Skipping explicit NCCL process-group destroy on normal trainer exit.' \
        "$rank0_log"
}

assert_only_final_checkpoint() {
    local -a checkpoint_names=()
    [[ -d "$RUN/checkpoints" ]] || die "checkpoint 根目录不存在"
    mapfile -t checkpoint_names < <(
        find "$RUN/checkpoints" -mindepth 1 -maxdepth 1 -type d \
            -name 'global_step_*' -printf '%f\n' | sort
    )
    ((${#checkpoint_names[@]} == 1)) || \
        die "预期恰好一个 checkpoint，实际为：${checkpoint_names[*]:-(none)}"
    [[ "${checkpoint_names[0]}" == "global_step_${FINAL_STEP}" ]] || \
        die "唯一 checkpoint 不是 global_step_${FINAL_STEP}：${checkpoint_names[0]}"
    [[ ! -e "$RUN/checkpoints/global_step_1250" ]] || \
        die "发现不应保存的 epoch-1 checkpoint：global_step_1250"
}

wait_for_idle_gpus() {
    local deadline=$(( $(date +%s) + GPU_WAIT_TIMEOUT_SECONDS ))
    local output
    local -a gpu_values
    local -a busy
    local idle_streak=0
    local memory
    local utilization

    while true; do
        output="$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" \
            || die "nvidia-smi 查询失败"
        mapfile -t gpu_values <<< "$output"
        ((${#gpu_values[@]} == 8)) || \
            die "预期 8 张 GPU，nvidia-smi 返回 ${#gpu_values[@]} 行"
        busy=()
        for index in "${!gpu_values[@]}"; do
            IFS=',' read -r memory utilization <<< "${gpu_values[$index]}"
            memory="${memory//[[:space:]]/}"
            utilization="${utilization//[[:space:]]/}"
            [[ "$memory" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ ]] || \
                die "无法解析 GPU $index 状态：${gpu_values[$index]}"
            if ((memory >= GPU_IDLE_MEMORY_MIB || utilization >= GPU_IDLE_UTILIZATION_PERCENT)); then
                busy+=("gpu${index}=${memory}MiB/${utilization}%")
            fi
        done
        if ((${#busy[@]} == 0)); then
            ((idle_streak += 1))
            if ((idle_streak >= GPU_IDLE_CONFIRMATIONS)); then
                log "8 张 GPU 已连续 ${GPU_IDLE_CONFIRMATIONS} 次确认空闲。"
                return 0
            fi
            log "GPU 空闲确认 ${idle_streak}/${GPU_IDLE_CONFIRMATIONS}。"
        else
            idle_streak=0
            log "GPU 尚未空闲：${busy[*]}。"
        fi
        if (( $(date +%s) >= deadline )); then
            die "等待 GPU 空闲超时：${busy[*]}"
        fi
        log "${GPU_WAIT_POLL_SECONDS}s 后重新检查 GPU。"
        sleep "$GPU_WAIT_POLL_SECONDS"
    done
}

cd "$ROOT"
log "run_id=$RUN_ID"
log "train_run=$RUN"
log "report_dir=$REPORT_DIR"

if ((SKIP_TRAIN == 0)); then
    wait_for_idle_gpus
    log "启动 8-GPU 正式训练：10,000 条、2 epoch、每轮 1,250 steps。"
    run_logged "$REPORT_DIR/training_launcher.log" /bin/bash "$TRAIN_LAUNCHER"
    normal_exit_seen || die "torchrun 返回成功，但 rank-0 日志没有 normal trainer exit 标记"
else
    normal_exit_seen || die "--skip-train 只允许复用正常退出的本实验训练"
    log "已核对训练 normal-exit 标记，从最终 checkpoint 验收继续。"
fi

assert_only_final_checkpoint
[[ -s "$RUN/checkpoints/global_step_${FINAL_STEP}/.metadata" ]] || \
    die "最终 DCP metadata 缺失"
[[ -s "$RUN/checkpoints/global_step_${FINAL_STEP}/hf_ckpt/config.json" ]] || \
    die "最终 HF config 缺失"

log "严格验收唯一的 epoch-2 DCP/HF checkpoint。"
run_logged "$REPORT_DIR/postprocess_hf.log" "$POSTPROCESS"
run_logged "$REPORT_DIR/postprocess_hf_check_only.log" "$POSTPROCESS" --check-only
assert_only_final_checkpoint

log "执行 step 2500 DCP/HF 全权重 bit-exact 校验。"
run_logged "$REPORT_DIR/verification/bitexact_step_${FINAL_STEP}.log" \
    env CUDA_VISIBLE_DEVICES="" \
    "$PY" "$VERIFY" \
    --run "$RUN" \
    --step "$FINAL_STEP" \
    --result-json "$REPORT_DIR/verification/bitexact_step_${FINAL_STEP}.json"

if ((SKIP_EVAL)); then
    log "--skip-eval 已指定；训练和 DCP/HF 验证完成。"
    exit 0
fi

log "创建不可变评测输入指纹。"
run_logged "$REPORT_DIR/evaluation_inputs_before.log" \
    "$PY" "$INPUT_LOCK" --run-id "$RUN_ID" --output-dir "$REPORT_DIR"

PREFLIGHT_DIR="$REPORT_DIR/opencompass_preflight"
PREFLIGHT_CACHE="$ROOT/eval_cache/hf_qwen3_0_6b_baseinit_n10000_epoch2_preflight"
mkdir -p "$PREFLIGHT_DIR" "$PREFLIGHT_CACHE"
log "执行 epoch-2 模型 OpenCompass infer/eval dry-run。"
for phase in infer eval; do
    run_logged "$REPORT_DIR/opencompass_preflight_${phase}.log" \
        env CUDA_VISIBLE_DEVICES="" \
        HF_HOME="$PREFLIGHT_CACHE" \
        HF_MODULES_CACHE="$PREFLIGHT_CACHE/modules" \
        "$PY" "$OPENCOMPASS/run.py" \
        --config-dir "$ROOT/eval_configs/opencompass" \
        --models hf_qwen3_0_6b_baseinit_n10000_epoch2_ruler16k \
        --datasets ruler_16k_gen \
        --summarizer qwen3_ruler_16k \
        --max-num-workers 2 \
        --max-workers-per-gpu 1 \
        --work-dir "$PREFLIGHT_DIR/$phase" \
        --mode "$phase" \
        --reuse "$RUN_ID" \
        --dry-run
done

wait_for_idle_gpus
log "启动 epoch 2 RULER-16K：两张 GPU、两个并行推理 worker。"
run_logged "$REPORT_DIR/opencompass_launcher.log" \
    /bin/bash "$EVAL_LAUNCHER" "$RUN_ID"

log "重新核对不可变输入，防止评测期间权重或配置发生变化。"
run_logged "$REPORT_DIR/evaluation_inputs_after.log" \
    "$PY" "$INPUT_LOCK" --run-id "$RUN_ID" --output-dir "$REPORT_DIR"

log "严格审计评测产物并生成分数报告。"
run_logged "$REPORT_DIR/audit.log" \
    "$PY" "$AUDITOR" "$RUN_ID" \
    --output-dir "$REPORT_DIR" \
    --require-bitexact

log "全部完成。"
log "Markdown: $REPORT_DIR/report.md"
log "CSV:      $REPORT_DIR/scores.csv"
log "Audit:    $REPORT_DIR/audit.json"
