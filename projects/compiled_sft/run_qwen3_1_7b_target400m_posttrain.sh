#!/usr/bin/env bash
# Complete the Qwen3-1.7B target-400M workflow after the three-epoch training run.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VEOMNI="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
ROOT="$(cd -- "$VEOMNI/.." && pwd)"
WORKSPACE_ROOT="$(cd -- "$ROOT/../.." && pwd)"
STORAGE_ROOT="$(cd -- "$WORKSPACE_ROOT/.." && pwd)"
OPENCOMPASS="$WORKSPACE_ROOT/code/eval/opencompass"
PY="${PY:-python}"
RUN="$STORAGE_ROOT/ckpts/qwen3_1_7b_compiled_sft_16k_target400m_seed42_n95240"
POSTPROCESS="$VEOMNI/projects/compiled_sft/postprocess_qwen3_1_7b_target400m_hf.sh"
VERIFY="$VEOMNI/projects/compiled_sft/verify_dcp_hf_bitexact.py"
EVAL_LAUNCHER="$ROOT/eval_configs/opencompass/run_qwen3_1_7b_target400m_ruler16k_fourway.sh"
AUDITOR="$ROOT/eval_configs/opencompass/audit_qwen3_1_7b_target400m_ruler16k.py"
INPUT_LOCK="$ROOT/eval_configs/opencompass/lock_qwen3_1_7b_target400m_eval_inputs.py"

STEPS=(11905 23810 35715)
RUN_ID="ruler16k_target400m_2gpu_$(date +%Y%m%d_%H%M%S)"
WAIT=0
SKIP_EVAL=0
WAIT_TIMEOUT_SECONDS="${WAIT_TIMEOUT_SECONDS:-43200}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-60}"
GPU_WAIT_TIMEOUT_SECONDS="${GPU_WAIT_TIMEOUT_SECONDS:-3600}"
GPU_WAIT_POLL_SECONDS="${GPU_WAIT_POLL_SECONDS:-30}"
GPU_IDLE_MEMORY_MIB="${GPU_IDLE_MEMORY_MIB:-1024}"
GPU_IDLE_UTILIZATION_PERCENT="${GPU_IDLE_UTILIZATION_PERCENT:-5}"
GPU_IDLE_CONFIRMATIONS="${GPU_IDLE_CONFIRMATIONS:-2}"

usage() {
    cat <<EOF
用法：
  $(basename "$0") [--wait] [--run-id ID] [--skip-eval]

完整流程：
  1. 要求 step 35715 产物完整，并核对 rank-0 日志中的 normal trainer exit；
  2. 严格检查三个 DCP，将 epoch 1/2 转成 HF，验收三个 HF；
  3. 三个 step 分别执行 DCP -> HF 全权重 bit-exact 校验；
  4. 锁定权重/配置指纹，并对四个配置分别执行 infer/eval dry-run；
  5. 等待 8 张 GPU 空闲，然后四路并行评测（每个模型两张卡）；
  6. 严格审计产物并生成 comparison.md/csv 和 audit.json。

选项：
  --wait          训练尚未结束时持续等待；默认会立即报错退出
  --run-id ID     指定 OpenCompass run ID；默认带当前时间戳
  --skip-eval     只完成 HF 转换和 bit-exact 校验，不启动评测
  -h, --help      显示帮助

可调环境变量：
  WAIT_TIMEOUT_SECONDS       --wait 最长等待时间，默认 43200（12 小时）
  WAIT_POLL_SECONDS          训练完成轮询间隔，默认 60 秒
  GPU_WAIT_TIMEOUT_SECONDS   等待 GPU 空闲的最长时间，默认 3600 秒
  GPU_WAIT_POLL_SECONDS      GPU 轮询间隔，默认 30 秒
  GPU_IDLE_MEMORY_MIB        单卡低于该显存视为空闲，默认 1024 MiB
  GPU_IDLE_UTILIZATION_PERCENT
                             单卡低于该利用率视为空闲，默认 5%
  GPU_IDLE_CONFIRMATIONS     连续空闲确认次数，默认 2

脚本保守且可重跑：已有 hf_ckpt 不会被覆盖；评测补跑必须复用相同
run ID，checkpoint 或配置发生变化时必须使用新的 run ID。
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
        --wait)
            WAIT=1
            shift
            ;;
        --run-id)
            (($# >= 2)) || die "--run-id 缺少参数"
            RUN_ID="$2"
            shift 2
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
require_positive_integer WAIT_TIMEOUT_SECONDS "$WAIT_TIMEOUT_SECONDS"
require_positive_integer WAIT_POLL_SECONDS "$WAIT_POLL_SECONDS"
require_positive_integer GPU_WAIT_TIMEOUT_SECONDS "$GPU_WAIT_TIMEOUT_SECONDS"
require_positive_integer GPU_WAIT_POLL_SECONDS "$GPU_WAIT_POLL_SECONDS"
require_positive_integer GPU_IDLE_MEMORY_MIB "$GPU_IDLE_MEMORY_MIB"
require_positive_integer GPU_IDLE_UTILIZATION_PERCENT "$GPU_IDLE_UTILIZATION_PERCENT"
require_positive_integer GPU_IDLE_CONFIRMATIONS "$GPU_IDLE_CONFIRMATIONS"

[[ -d "$RUN" ]] || die "训练输出目录不存在：$RUN"
[[ -x "$POSTPROCESS" ]] || die "HF 后处理脚本不存在或不可执行：$POSTPROCESS"
[[ -f "$VERIFY" ]] || die "bit-exact 验证脚本不存在：$VERIFY"
[[ -x "$EVAL_LAUNCHER" ]] || die "评测启动器不存在或不可执行：$EVAL_LAUNCHER"
[[ -f "$AUDITOR" ]] || die "评测审计脚本不存在：$AUDITOR"
[[ -f "$INPUT_LOCK" ]] || die "评测输入锁定脚本不存在：$INPUT_LOCK"
command -v -- "$PY" >/dev/null 2>&1 || die "Python 不存在或不可执行：$PY"
PY="$(command -v -- "$PY")"
[[ -f "$OPENCOMPASS/run.py" ]] || die "OpenCompass 入口不存在：$OPENCOMPASS/run.py"
command -v flock >/dev/null 2>&1 || die "缺少 flock 命令"
command -v rg >/dev/null 2>&1 || die "缺少 rg 命令"
command -v setsid >/dev/null 2>&1 || die "缺少 setsid 命令"
if ((SKIP_EVAL == 0)); then
    command -v nvidia-smi >/dev/null 2>&1 || die "缺少 nvidia-smi 命令"
fi

REPORT_DIR="$ROOT/eval_outputs/qwen3_1_7b_target400m_ruler16k_fourway/$RUN_ID"
mkdir -p "$REPORT_DIR/verification"

# Prevent two post-training pipelines from converting the same checkpoints at once.
exec 9>"$RUN/.qwen3_1_7b_target400m_posttrain.lock"
flock -n 9 || die "已有另一个 target400m 后处理流程持有锁：$RUN"

export PYTHONPATH="$VEOMNI:$ROOT/eval_compat:$OPENCOMPASS${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZER_MODEL="$STORAGE_ROOT/models/Qwen3-1.7B"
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
    rg -qF \
        'Skipping explicit NCCL process-group destroy on normal trainer exit.' \
        "$rank0_log"
}

completion_check() {
    local final="$RUN/checkpoints/global_step_35715"
    [[ -s "$final/.metadata" ]] || return 1
    [[ -s "$final/hf_ckpt/config.json" ]] || return 1
    normal_exit_seen || return 1
    "$POSTPROCESS" --check-only
}

wait_for_training() {
    local deadline=$(( $(date +%s) + WAIT_TIMEOUT_SECONDS ))
    local attempt_log="$REPORT_DIR/training_completion_check.latest.log"
    local temporary="$attempt_log.tmp.$$"

    while true; do
        if completion_check >"$temporary" 2>&1; then
            mv -f -- "$temporary" "$attempt_log"
            cat "$attempt_log"
            log "训练正常退出，三个 DCP 和最终 HF 已通过完整性门槛。"
            return 0
        fi
        mv -f -- "$temporary" "$attempt_log"
        if (( $(date +%s) >= deadline )); then
            cat "$attempt_log" >&2
            die "等待训练完成超时（${WAIT_TIMEOUT_SECONDS}s）"
        fi
        log "训练尚未满足完成门槛；${WAIT_POLL_SECONDS}s 后重试。"
        sleep "$WAIT_POLL_SECONDS"
    done
}

cd "$ROOT"
log "run_id=$RUN_ID"
log "report_dir=$REPORT_DIR"

if ((WAIT)); then
    wait_for_training
else
    normal_exit_seen || die \
        "尚未发现 normal trainer exit；训练未完成时请添加 --wait"
    log "核对训练完成产物。"
    run_logged "$REPORT_DIR/training_completion_check.log" \
        "$POSTPROCESS" --check-only
fi

log "转换并验收三个 Hugging Face checkpoint。"
run_logged "$REPORT_DIR/postprocess_hf.log" "$POSTPROCESS"

log "逐个执行 DCP/HF bit-exact 校验（每个 step 独立进程）。"
for step in "${STEPS[@]}"; do
    run_logged "$REPORT_DIR/verification/bitexact_step_${step}.log" \
        env CUDA_VISIBLE_DEVICES="" \
        "$PY" "$VERIFY" \
        --run "$RUN" \
        --step "$step" \
        --result-json "$REPORT_DIR/verification/bitexact_step_${step}.json"
done

if ((SKIP_EVAL)); then
    log "--skip-eval 已指定；HF 转换与 bit-exact 校验完成，未启动评测。"
    exit 0
fi

log "创建或核对 run ID 的不可变评测输入清单。"
run_logged "$REPORT_DIR/evaluation_inputs_before.log" \
    "$PY" "$INPUT_LOCK" \
    --run-id "$RUN_ID" \
    --output-dir "$REPORT_DIR"

PREFLIGHT_DIR="$REPORT_DIR/opencompass_preflight"
PREFLIGHT_CACHE="$ROOT/eval_cache/hf_qwen3_1_7b_target400m_preflight"
mkdir -p "$PREFLIGHT_DIR" "$PREFLIGHT_CACHE"
MODEL_CONFIGS=(
    hf_qwen3_1_7b_target400m_base_ruler16k
    hf_qwen3_1_7b_target400m_sft_epoch1_ruler16k
    hf_qwen3_1_7b_target400m_sft_epoch2_ruler16k
    hf_qwen3_1_7b_target400m_sft_epoch3_ruler16k
)
log "逐一执行四模型 OpenCompass dry-run（每模型两个 worker）。"
for model_config in "${MODEL_CONFIGS[@]}"; do
    for phase in infer eval; do
        run_logged "$REPORT_DIR/opencompass_preflight_${model_config}_${phase}.log" \
            env CUDA_VISIBLE_DEVICES="" \
            HF_HOME="$PREFLIGHT_CACHE" \
            HF_MODULES_CACHE="$PREFLIGHT_CACHE/modules" \
            "$PY" "$OPENCOMPASS/run.py" \
            --config-dir "$ROOT/eval_configs/opencompass" \
            --models "$model_config" \
            --datasets ruler_16k_gen \
            --summarizer qwen3_ruler_16k \
            --max-num-workers 2 \
            --max-workers-per-gpu 1 \
            --work-dir "$PREFLIGHT_DIR/$model_config" \
            --mode "$phase" \
            --reuse "$RUN_ID" \
            --dry-run
    done
done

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

wait_for_idle_gpus
log "启动 baseline + epoch1/2/3 四路 RULER16K；每个模型使用两张卡。"
run_logged "$REPORT_DIR/opencompass_fourway_launcher.log" \
    /bin/bash "$EVAL_LAUNCHER" "$RUN_ID"

log "严格审计评测产物，并重新计算权重/配置指纹后生成 comparison 报告。"
run_logged "$REPORT_DIR/audit.log" \
    "$PY" "$AUDITOR" "$RUN_ID" \
    --output-dir "$REPORT_DIR" \
    --require-bitexact

log "全部完成。"
log "Markdown: $REPORT_DIR/comparison.md"
log "CSV:      $REPORT_DIR/comparison.csv"
log "Audit:    $REPORT_DIR/audit.json"
