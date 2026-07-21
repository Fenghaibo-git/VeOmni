# Qwen3 Router：从 Docker 启动到 loss 与 checkpoint

本文说明 `qwen3_router` 在当前 VeOmni 分支中的完整训练链路。它既是运行手册，也是 modeling 的结构说明。

> `veomni-new-model` 只是“新增模型”工作流的代号，不是模型名。实际目录、Python 类、配置和分支均使用 `qwen3_router` / `Qwen3RouterForCausalLM`。

## 1. 先看整体 pipeline

```text
Docker + torchrun(8 ranks)
  -> tasks/train_torch.py
  -> 读取 YAML，构造 ChatML SFT batch
  -> build_foundation_model()
  -> 读取派生 Qwen3 config
  -> architectures[0] == Qwen3RouterForCausalLM
  -> VeOmni ModelRegistry 选择自定义 modeling
  -> 从原始 Qwen3-0.6B 目录加载同名 backbone 权重
  -> 每层交错计算 Always-Full 主干和 Local shadow
  -> 比较 Full/Local 下一词分布，生成 router 软标签
  -> Router BCE loss
  -> backward（只有 router_head 有梯度）
  -> clip grad -> AdamW step -> scheduler step
  -> 按 save_steps/save_epochs 写 DCP checkpoint
```

当前 10-step 配置使用 SFT 格式的 ChatML 数据，但训练目标不是标准 causal-LM cross entropy。Full 和 Local 两条 oracle 都冻结，只训练 Router。因此更准确的名字是“使用 SFT 数据进行 Router bootstrap 验证”。

关键路径如下：

| 用途 | 路径 |
|---|---|
| 分支 | `training/qwen3-router-a100-cu126` |
| modeling | `veomni/models/transformers/qwen3_router/modeling_qwen3_router.py` |
| 派生模型配置 | `configs/model_configs/qwen3_router/Qwen3Router-0.6B/config.json` |
| 10-step 配置 | `configs/sft/qwen3_router_0_6b_bootstrap_10step.yaml` |
| 原始预训练权重/Tokenizer | `/mgData4/models/Qwen3-0.6B` |
| SFT smoke 数据 | `/mgData4/datasets/processed/Dolci-Instruct-SFT-veomni-smoke/data` |
| run 输出 | `/mgData4/ckpts/veomni_qwen3_router_0_6b_bootstrap_10step` |

## 2. Docker 环境

验证使用本地镜像：

```text
veomni:a100-cu126-torch271-tf451
Python 3.10
PyTorch 2.7.1 + CUDA 12.6
Transformers 4.51.3
FlashAttention 2.7.4.post1
Liger Kernel 0.5.6
```

Docker 镜像是本机运行产物，不属于 Git 提交内容。若当前 shell 尚未刷新 `docker` 组，可用 `newgrp docker`，也可像下文一样在单条命令外包一层 `sg docker -c`。

先确认 GPU 容器可见：

```bash
sg docker -c "docker run --rm --gpus all \
  veomni:a100-cu126-torch271-tf451 \
  nvidia-smi"
```

测试 modeling：

```bash
cd /mgData4/fhb/code/training/.veomni-worktrees/qwen3-router

sg docker -c "docker run --rm --gpus 'device=0' \
  --ipc=host --network=host \
  --user 1000:1000 --group-add 998 \
  -e HOME=/mgData4/datasets/cache/veomni-docker/home \
  -e HF_HOME=/mgData4/datasets/cache/veomni-docker/huggingface \
  -e CUDA_CACHE_PATH=/mgData4/datasets/cache/veomni-docker/cuda \
  -e TORCHINDUCTOR_CACHE_DIR=/mgData4/datasets/cache/veomni-docker/torchinductor \
  -e TRITON_CACHE_DIR=/mgData4/datasets/cache/veomni-docker/triton \
  -e XDG_CACHE_HOME=/mgData4/datasets/cache/veomni-docker/xdg \
  -e PYTHONPATH=/workspace/VeOmni \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v /mgData4:/mgData4 \
  -v /mgData4/fhb/code/training/.veomni-worktrees/qwen3-router:/workspace/VeOmni \
  -w /workspace/VeOmni \
  veomni:a100-cu126-torch271-tf451 \
  pytest -q tests/models/test_qwen3_router.py"
```

缓存始终写到 `/mgData4/datasets/cache/veomni-docker`，不会污染源码树。

## 3. 启动 8 卡、10-step 验证

```bash
cd /mgData4/fhb/code/training/.veomni-worktrees/qwen3-router

sg docker -c "docker run --rm --gpus all \
  --ipc=host --network=host --init \
  --ulimit memlock=-1:-1 \
  --ulimit stack=67108864:67108864 \
  --user 1000:1000 --group-add 998 \
  -e HOME=/mgData4/datasets/cache/veomni-docker/home \
  -e HF_HOME=/mgData4/datasets/cache/veomni-docker/huggingface \
  -e HF_DATASETS_CACHE=/mgData4/datasets/cache/veomni-docker/huggingface/datasets \
  -e CUDA_CACHE_PATH=/mgData4/datasets/cache/veomni-docker/cuda \
  -e TORCHINDUCTOR_CACHE_DIR=/mgData4/datasets/cache/veomni-docker/torchinductor \
  -e TORCH_EXTENSIONS_DIR=/mgData4/datasets/cache/veomni-docker/torch-extensions \
  -e TRITON_CACHE_DIR=/mgData4/datasets/cache/veomni-docker/triton \
  -e XDG_CACHE_HOME=/mgData4/datasets/cache/veomni-docker/xdg \
  -e PYTHONPATH=/workspace/VeOmni \
  -e NCCL_DEBUG=WARN \
  -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v /mgData4:/mgData4 \
  -v /mgData4/fhb/code/training/.veomni-worktrees/qwen3-router:/workspace/VeOmni \
  -w /workspace/VeOmni \
  veomni:a100-cu126-torch271-tf451 \
  torchrun \
    --nnodes=1 \
    --node-rank=0 \
    --nproc-per-node=8 \
    --master-addr=127.0.0.1 \
    --master-port=29627 \
    tasks/train_torch.py \
    configs/sft/qwen3_router_0_6b_bootstrap_10step.yaml"
```

这里的并行方式是 8-rank DDP：`global_batch_size=8`、`micro_batch_size=1`、梯度累积为 1。`ulysses_parallel_size=1` 是硬性要求，因为当前 Router BlockMask 尚未实现 sequence-parallel 切分。

## 4. 启动脚本逐层发生了什么

### 4.1 `tasks/train_torch.py`

入口脚本依次完成：

1. 解析 YAML，初始化 NCCL process group 和 device mesh。
2. 根据 `data_type: conversation` 创建 ChatML 模板和 mapping dataset。
3. DataLoader 产生 `input_ids`、二维 `attention_mask` 和 `labels`。
4. 调用 `build_foundation_model()` 创建模型。
5. 应用 DDP，收集所有 `requires_grad=True` 的参数创建 AdamW。
6. 每个 step 调用 `model(**micro_batch, use_cache=False).loss`。
7. 执行 `loss.backward()`、梯度裁剪、`optimizer.step()`、scheduler step 和清梯度。
8. 根据配置保存 checkpoint。

若 modeling 返回 `training_metrics`，通用训练入口会把标量追加到进度条和 `train_metrics.jsonl`，启用 W&B 时也会同步上报。`qwen3_router` 当前报告 hard-label Full 比例、0.5 阈值下的预测 Full 比例、平均 Forward KL 和本步实际正类权重。

新版数据兼容逻辑会从标准 `messages` 中自动把 assistant 内容标成 causal-LM target，不需要额外的 `loss_mask` 字段。对当前默认 `router_target_only: false` 而言，Router loss 覆盖所有有效 token；`labels` 仍由通用 SFT 数据链路生成，但不参与筛选。若设置 `router_target_only: true`，才只在下一 token 属于 assistant target 的位置训练 Router。

### 4.2 VeOmni 为什么加载这个 modeling

模型选择由配置和权重两个不同路径控制：

```yaml
model:
  config_path: /workspace/VeOmni/configs/model_configs/qwen3_router/Qwen3Router-0.6B
  model_path: /mgData4/models/Qwen3-0.6B
  tokenizer_path: /mgData4/models/Qwen3-0.6B
  force_use_huggingface: false
```

- `config_path` 中的 `architectures[0]` 是 `Qwen3RouterForCausalLM`。
- `veomni/models/registry.py` 扫描 `veomni.models.transformers`，发现文件底部的 `ModelClass = Qwen3RouterForCausalLM`。
- `veomni/models/loader.py` 因 `force_use_huggingface=false` 选择 `CustomizedModelingLoader`。
- `model_path` 只提供预训练 tensor，不决定 Python modeling。

因此训练时实际执行的是：

```text
veomni/models/transformers/qwen3_router/modeling_qwen3_router.py
  -> Qwen3RouterForCausalLM
  -> Qwen3RouterModel
  -> Qwen3RouterDecoderLayer
  -> Qwen3RouterAttention
```

不会执行原目录中的 `Qwen3ForCausalLM`。`model_type` 仍为 `qwen3`，这样可以继续使用 Transformers 4.51.3 的 `Qwen3Config` 和 tokenizer 体系；真正区分实现的是 `architectures`。

### 4.3 为什么原权重可以直接加载

`qwen3_router` 是 Qwen3 modeling 的物理副本，backbone 的模块层级和参数名保持不变，例如：

```text
model.embed_tokens
model.layers.<n>.self_attn.{q_proj,k_proj,v_proj,o_proj}
model.layers.<n>.mlp.{gate_proj,up_proj,down_proj}
model.layers.<n>.{input_layernorm,post_attention_layernorm}
model.norm
lm_head
```

新增参数只位于：

```text
router_head.history_norm.weight
router_head.embedding_norm.weight
router_head.input_projection.{weight,bias}
router_head.output_projection.{weight,bias}
```

Qwen3-0.6B 总参数为 `596,577,281`，其中只有 Router 的 `527,361` 个参数可训练。加载原权重时仅上述 6 个新 tensor 是 missing keys，并由模型初始化；所有原 Qwen3 tensor 名称和 shape 均匹配。

## 5. 双流 modeling 的数据与结构

Attention 的逐公式推导、safe dummy 处理以及 commit `de22fa0c` 的两个边界测试，见 [Qwen3 Router Attention 语义与边界验证](qwen3_router_attention_semantics.md)。

### 5.1 两条流的定义

初始时两条流完全相同：

```text
x_full^0  = token_embedding(input_ids)
x_local^0 = token_embedding(input_ids)
```

每层交错推进：

```text
                       +--> Full Q/K/V -- FlashAttention2 causal --+
x_full -- shared norm -+                                         +--> residual + shared MLP --> next x_full
                       |
                       +-- Full K/V ------------------------+
                                                          |
x_local -- shared norm --> Local Q/K/V                     |
                           Local Q x historical Full K/V --+--> Flex past output
                           Local Q x current Local K/V --------> FP32 online merge
                                                                  |
                              residual + shared MLP <--------------+--> next x_local
```

两条流共享预训练 Qwen3 的投影、norm、MLP 和输出头，但 hidden state 不同。

- Full 是标准 causal attention，历史和当前位置均来自 Full state。
- Local shadow 的 query 来自当前 Local state。
- Local shadow 读取的历史 K/V 全部来自 Full state。
- 当前位置的 K/V 来自当前 Local state。
- 任意 shadow 位置都不会把自己的 K/V 传给下一个 shadow 位置。

最后一点保证所有 token 的“只在当前位置 Local”反事实可以并行计算。

### 5.2 Local mask

设 sink token 数为 `S`，window 长度为 `W`（包含当前位置），query 位置为 `t`。FlexAttention 只计算过去位置 `j<t`：

```text
valid(query) AND valid(key)
AND same_packed_segment
AND j < t
AND (j < S OR j >= t - W + 1)
```

当前默认 `S=4`、`W=128`。当前位置不放进 FlexAttention，而是在下一步用 Local self K/V 合并。

对于一个没有任何过去 token 的行，FlexAttention kernel 仍需要安全输入。BlockMask 暂时放入 dummy 对角线；kernel 返回后，代码将这一行覆盖成严格的空历史语义：

```text
past_output = 0
past_lse    = -inf
```

然后再合并真实 Local self。

PyTorch 2.7.1 在 Qwen3-0.6B 的真实形状 `T=116, Hq=16, Hkv=8, D=128` 上，若设置 `ROWS_GUARANTEED_SAFE=True` 会产生 NaN。生产实现固定使用 `False`，测试中也包含这个精确形状的回归用例。

### 5.3 GQA 与 online-softmax merge

历史分支直接向 FlexAttention 传入 `Hq=16`、`Hkv=8` 并启用 GQA。Local self K/V 用与 Qwen3 一致的 head mapping 扩展到 query heads。

FlexAttention 返回过去集合的输出 `O_past` 和 log-sum-exp `L_past`。当前 Local self score 为：

```text
s_self = dot(Q_local, K_local_self) / sqrt(head_dim)
```

FP32 合并公式为：

```text
L = logaddexp(L_past, s_self)
w_past = exp(L_past - L)
w_self = exp(s_self - L)
O = w_past * O_past + w_self * V_local_self
```

这同时修正 softmax 分母和 value 分子，严格等价于“历史 Full KV + 当前 Local KV”。不能简单从 LSE 中减去 Full self score 再加 Local self score。

## 6. Router feature、target 与 loss

### 6.1 决策时序

位置 `t` 的 attention action 必须在该层 attention 执行前决定，因此 Router 不能读取已经受 action 影响的 `h_t`。当前特征为：

```text
history_t = full_final_hidden_{t-1}
context_length_t = position_id_t + 1
log_context_t = log(1 + context_length_t) / log(1 + max_position_embeddings)
coverage_t = min(router_window_size, context_length_t) / context_length_t

feature_t = concat(
  history_t,
  token_embedding_t,
  log_context_t,
  coverage_t,
)
```

在序列起点以及 packed sequence 的每次 `position_id == 0` 处，历史 hidden 被清零。Router head 为：

```text
RMSNorm(history) + RMSNorm(current embedding) + 2 context features
  -> Linear(2050, 256)
  -> SiLU
  -> Linear(256, 1)
  -> router_logit_t
```

### 6.2 Full/Local 分布差异

对最终 hidden state 复用冻结的 `lm_head`。为避免一次保留 `[B,T,V]` 的两份大 logits，代码按 token 维每 16 个位置分块计算。

令蒸馏温度为 `tau_d`：

```text
p_full  = softmax(logits_full  / tau_d)
p_local = softmax(logits_local / tau_d)
d_t = tau_d^2 * KL(stopgrad(p_full) || p_local)
```

第一版默认使用最直接的 hard label：

```text
y_t = 1[d_t > delta]
```

也保留可选的 soft-label 消融：

```text
y_t = sigmoid((d_t - delta) / tau_r)
```

当前验证值是 `delta=0.05`、`tau_r=0.02`。`tau_r` 只在开启 soft label 时使用。阈值尚未校准，只适合工程连通性验证；正式训练前应先统计 KL 分布和正样本率。

### 6.3 最终 loss

Router loss 是带正负样本权重的 token-wise BCE。默认在每个 DDP global batch 上统计 hard-label 类别数量并取：

```text
positive_weight = num_local / num_full
```

然后计算：

```text
BCE_t = binary_cross_entropy_with_logits(router_logit_t, y_t)
weight_t = y_t * positive_weight + (1-y_t) * negative_weight
loss = router_loss_weight * sum(BCE_t * weight_t * mask_t) / sum(mask_t)
```

变长 DDP batch 使用全局有效 token 数归一化，不会让每个 rank 的不同序列长度获得相同权重。两条 oracle forward、KL target 和 feature history 均没有梯度。`requires_grad=True` 只出现在 `router_head.*`，因此 `loss.backward()` 只构造和同步 Router 梯度。Backbone 保持 BF16；Router 的输入、参数、logit 和 BCE 均强制为 FP32。

这不是标准 SFT 的 vocabulary cross entropy。如果要同时训练 backbone，需要单独设计联合 loss、解冻策略和内存方案，不能只把当前冻结开关去掉。

## 7. 关键配置项

| 配置 | 当前值 | 含义 |
|---|---:|---|
| `router_sink_size` | 4 | 每个 segment 的 attention sink 数 |
| `router_window_size` | 128 | 包含当前位置的 recent window |
| `router_hidden_size` | 256 | Router MLP 隐层 |
| `router_kl_chunk_size` | 16 | 每次计算 vocabulary KL 的 token 数 |
| `router_distill_temperature` | 1.0 | Full/Local KL 温度 |
| `router_kl_threshold` | 0.05 | Full 必要性的临时阈值 |
| `router_target_temperature` | 0.02 | 软标签 sigmoid 温度 |
| `router_use_soft_targets` | false | false=hard label；true=soft-label 消融 |
| `router_auto_positive_weight` | true | 按 DDP global batch 自动计算正类权重 |
| `router_target_only` | false | false=所有有效 token；true=仅 SFT target |
| `router_check_finite` | true | 每层检查 NaN/Inf；正式长训可关闭以减少同步 |
| `use_cache` | false | oracle 训练不支持生成式 KV cache |

## 8. checkpoint 如何保存与恢复

当前 10-step smoke 配置在最后一步保存一次原生 DCP：

```yaml
save_steps: 10
save_epochs: 0
save_hf_weights: false
```

因此它会写：

```text
/mgData4/ckpts/veomni_qwen3_router_0_6b_bootstrap_10step/
  veomni_cli.yaml
  model_assets/
  checkpoints/global_step_10/
```

该 checkpoint 同时验证模型、优化器、scheduler、DataLoader、环境计量器和 RNG 状态能通过 VeOmni 原生 DCP 保存与恢复。它是 `/mgData4/ckpts` 下的运行产物，不进入 Git。

正式训练可改为：

```yaml
save_steps: 100
save_epochs: 0
save_hf_weights: false
```

VeOmni 会把以下状态交给 DCP Checkpointer：

```text
model
optimizer
extra_state.global_step
extra_state.lr_scheduler
extra_state.train_dataloader
extra_state.environ_meter
extra_state.torch_rng_state
```

并写入：

```text
/mgData4/ckpts/<run>/checkpoints/global_step_<step>/
```

恢复时在 YAML 中设置：

```yaml
load_checkpoint_path: /mgData4/ckpts/<run>/checkpoints/global_step_<step>
```

本次 step-11 恢复验证直接在启动命令末尾覆盖参数：

```bash
--train.output_dir /mgData4/ckpts/veomni_qwen3_router_0_6b_bootstrap_resume_step11 \
--train.max_steps 11 \
--train.load_checkpoint_path \
  /mgData4/ckpts/veomni_qwen3_router_0_6b_bootstrap_10step/checkpoints/global_step_10 \
--train.save_steps 0
```

不要写字符串 `"null"`；不恢复时直接省略该字段。若开启 `save_hf_weights: true`，训练结束后还会将最后一个 DCP checkpoint 转成 `hf_ckpt/`。当前 Checkpointer 接收的是完整模型状态，即使 backbone 冻结也不等同于“只保存 527k Router 参数”；正式长训需要提前评估存储量。

## 9. 已验证结果

Qwen3-0.6B、8×A100、hard-WBCE 10 step 的最终实际结果：

```text
loss:        0.97, 0.96, 0.84, 0.91, 0.99, 1.05, 0.89, 0.97, 1.05, 0.95
grad_norm:   0.43, 0.41, 0.39, 0.55, 0.45, 0.49, 0.34, 0.33, 0.77, 0.49
target_rate: 0.300, 0.298, 0.387, 0.339, 0.275, 0.247, 0.347, 0.281, 0.232, 0.283
mean_kl:     0.407, 0.277, 0.513, 0.341, 0.444, 0.381, 0.366, 0.326, 0.302, 0.361
pos_weight:  2.331, 2.356, 1.586, 1.954, 2.635, 3.057, 1.885, 2.553, 3.311, 2.534
peak VRAM: 1.69 GiB / rank
exit code: 0
```

`global_step_10` 包含 266 个文件、1,510,330,382 bytes。随后真实加载该 DCP 并完成 step 11：`loss=0.96`、`grad_norm=0.31`、`target_rate=0.277`、`mean_kl=0.361`，进程退出码为 0。

模型测试覆盖：

- 原 Qwen3 backbone 与副本的 state-dict shape 一致；
- 只有 `router_head.*` 可训练；
- FP32 online merge 与 dense 参考一致；
- sink/window、padding、packed reset 和 GQA 与 dense 参考一致；
- 无可读历史时严格退化成 Local self；
- window 覆盖全部历史时整模型 Local/Full 对齐；
- PyTorch 2.7.1 的真实 T=116 NaN 回归；
- Router 输入的因果 shift、segment reset、context 和 coverage 特征；
- hard target、自动正类权重、target-only shift 和 token-global loss 归一化；
- tiny model forward/backward 的 loss、logits、target、KL 和 FP32 Router 梯度均有限。

## 10. 当前边界

- 这是 Always-Full parent 下的 one-step Local 反事实，不是长期 mixed-route rollout。
- 不支持 generation/KV-cache decoding。
- 不支持 Ulysses sequence parallel，必须设为 1。
- 只接受 dense 2-D attention mask；当前 smoke 配置关闭 `rmpad`。
- attention dropout 必须为 0，否则 oracle 差异会混入随机噪声。
- Full 使用 FlashAttention 2；Local 使用 PyTorch FlexAttention，两者缺一不可。
- `router_kl_threshold` 需要用真实数据校准。
- 10 steps 只能证明实现和训练链路可运行，不能说明 Router 已收敛或具有推理收益。
