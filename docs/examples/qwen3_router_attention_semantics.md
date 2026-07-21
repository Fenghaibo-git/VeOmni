# `de22fa0c`：Qwen3 Router Attention 语义与边界验证

本文解释 commit `de22fa0c` 如何验证 `qwen3_router` 的 Full/Local attention 语义，以及这些测试为什么足以锁定两个最重要的边界条件。

> 重要：`de22fa0c` 是纯测试提交，只修改了 `tests/models/test_qwen3_router.py`，没有修改 modeling。Full/Local attention 的主体实现在前序 commit `dcabb6b1` 中；`de22fa0c` 的作用是为该实现建立不可回退的语义契约。

![Attention semantic lock](../assets/qwen3_router_figures/01_attention_semantic_lock_de22fa0c.png)

## 1. Commit 实际做了什么

`de22fa0c` 的变更统计为：

```text
tests/models/test_qwen3_router.py | 94 lines changed
88 insertions, 6 deletions
```

它完成了三件事：

1. 重构 `_tiny_config()`，先建立 `router_config` 字典，再用测试参数覆盖默认值，使测试可以安全设置 `router_sink_size`、`router_window_size` 等字段。
2. 新增“没有可读历史时，Local attention 严格退化为当前 Local self”的 CUDA 测试。
3. 新增“Local window 覆盖全部历史时，Local 模型与 Full 模型对齐”的端到端 CUDA 测试。

因此，这个 commit 的核心不是增加一种 attention，而是回答两个问题：

- Local 历史集合为空时，数值保护用的 dummy token 会不会污染结果？
- Local 可见集合等于完整 causal 集合时，两条流能否退化为同一个模型？

## 2. 设计目标：Always-Full parent 下的一步 Local 反事实

当前实现训练的是 Router oracle，而不是动态解码器。模型在每一层同时推进两条流：

- Full stream：正常的完整 causal attention 主干；
- Local stream：在 Full 历史保持不变的前提下，考察当前位置采用 Local attention 的反事实结果。

定义第 $\ell$ 层、位置 $t$ 的两条 hidden state 为：

$$
h_{t}^{F,\ell},\qquad h_{t}^{L,\ell}.
$$

两条流初始都来自同一份 token embedding：

$$
h_{t}^{F,0}=h_{t}^{L,0}=e_t.
$$

每层分别投影 Q、K、V：

$$
Q^{F,\ell},K^{F,\ell},V^{F,\ell}
=\operatorname{ProjQKV}\!\left(\operatorname{Norm}(h^{F,\ell})\right),
$$

$$
Q^{L,\ell},K^{L,\ell},V^{L,\ell}
=\operatorname{ProjQKV}\!\left(\operatorname{Norm}(h^{L,\ell})\right).
$$

Full 和 Local 共享同一组投影参数、RMSNorm、RoPE、输出投影和 MLP 参数，但读取 K/V 的规则不同。

## 3. Full attention

Full 分支在位置 $t$ 读取同一 segment 中所有不晚于当前位置的有效 token：

$$
\mathcal{F}_t=\{j\mid 0\le j\le t,\ \operatorname{valid}(j),\ \operatorname{segment}(j)=\operatorname{segment}(t)\}.
$$

其 attention 为：

$$
s_{tj}^{F}=\frac{Q_t^F\left(K_j^F\right)^\top}{\sqrt{d_h}},
$$

$$
O_t^F
=\sum_{j\in\mathcal{F}_t}
\frac{\exp(s_{tj}^{F})}
{\sum_{k\in\mathcal{F}_t}\exp(s_{tk}^{F})}
V_j^F.
$$

`full_attention()` 通过 Transformers attention interface 分发。真实训练配置选择 FlashAttention 2；tiny 单元测试为了最小化依赖，将 Full 路径配置为 eager attention。

## 4. Local shadow attention

### 4.1 Local 历史集合

Local 分支使用 Local query，但历史 K/V 来自 Full stream。设：

- $S$ 为 `router_sink_size`；
- $W$ 为 `router_window_size`；
- $p_t$ 为 segment 内的 `position_id`。

位置 $t$ 的真实历史集合为：

$$
\mathcal{P}_t=
\left\{
j\ \middle|\
\begin{aligned}
&p_j<p_t,\\
&\operatorname{valid}(j),\\
&\operatorname{segment}(j)=\operatorname{segment}(t),\\
&\left(p_j<S\ \lor\ p_j\ge p_t-W+1\right)
\end{aligned}
\right\}.
$$

其中 $p_j<p_t$ 是严格的 past-only 条件，它确保 FlexAttention 部分不会读取当前位置的 Full K/V。

因此 Local 的有效 K/V 来源为：

$$
\left\{K_j^F,V_j^F\mid j\in\mathcal{P}_t\right\}
\cup
\left\{K_t^L,V_t^L\right\}.
$$

也就是说：

- 历史使用 Full K/V；
- 当前 token 使用 Local K/V；
- 不把当前 Full K/V 混进 Local 结果；
- 不使用历史 Local K/V 形成另一条长期 Local cache。

### 4.2 Packed sequence 隔离

代码在每次 `position_id == 0` 时累加 `segment_ids`：

```python
segment_ids = position_ids.eq(0).to(torch.int64).cumsum(dim=-1)
```

只有 query 和 key 的 `segment_ids` 相同时才允许读取。因此 packed batch 中前一个样本的 K/V 不会泄漏到后一个样本。

### 4.3 FlexAttention 历史计算

FlexAttention 只计算 Full 历史部分：

$$
s_{tj}^{P}=\frac{Q_t^L\left(K_j^F\right)^\top}{\sqrt{d_h}},
\qquad j\in\mathcal{P}_t.
$$

定义历史归一化常数：

$$
Z_t^P=\sum_{j\in\mathcal{P}_t}\exp(s_{tj}^{P}),
$$

历史 log-sum-exp 为：

$$
L_t^P=\log Z_t^P.
$$

FlexAttention 返回的历史输出为：

$$
O_t^P=
\frac{1}{Z_t^P}
\sum_{j\in\mathcal{P}_t}\exp(s_{tj}^{P})V_j^F.
$$

## 5. 为什么当前 Local self 必须单独合并

当前位置不能直接使用 Full self，因为我们需要构造“当前位置执行 Local action”的反事实。当前 Local self score 为：

$$
s_t^{\mathrm{self}}
=\frac{Q_t^L\left(K_t^L\right)^\top}{\sqrt{d_h}}.
$$

如果直接执行 $O_t^P+V_t^L$，softmax 分母就是错误的。正确做法是在 FP32 中进行 online-softmax 合并。

首先计算合并后的 log-sum-exp：

$$
L_t=\operatorname{logaddexp}\!\left(L_t^P,s_t^{\mathrm{self}}\right).
$$

两个分支的权重为：

$$
w_t^P=\exp(L_t^P-L_t),
$$

$$
w_t^{\mathrm{self}}=\exp(s_t^{\mathrm{self}}-L_t).
$$

最终 Local attention 输出为：

$$
O_t^L=w_t^P O_t^P+w_t^{\mathrm{self}}V_t^L.
$$

该公式同时修正：

- softmax 分母；
- 历史 value 的整体权重；
- 当前 Local value 的权重。

合并在 FP32 中完成，最终 attention output 再转换回原输出 dtype。

## 6. GQA 如何处理

Qwen3-0.6B 使用 grouped-query attention，query head 数量大于 KV head 数量。FlexAttention 历史部分通过：

```python
enable_gqa=self.num_key_value_groups > 1
```

直接启用 GQA。当前 Local self 没有经过 FlexAttention，因此需要显式把 $K_t^L,V_t^L$ 重复到 query-head 维度：

$$
K_{t,\mathrm{expanded}}^L
=\operatorname{repeat\_kv}(K_t^L,G),
$$

$$
V_{t,\mathrm{expanded}}^L
=\operatorname{repeat\_kv}(V_t^L,G),
$$

其中：

$$
G=\frac{N_{\mathrm{query\ heads}}}{N_{\mathrm{KV\ heads}}}.
$$

这样历史分支和当前 self 分支的 head 维度才能一致。

## 7. Safe dummy diagonal 为什么存在

FlexAttention kernel 不能安全处理完全没有可读 key 的 row。以下位置可能出现空历史：

- segment 的第一个 token；
- `sink_size = 0` 且 `window_size = 1`；
- padding 或其他无效位置。

因此 BlockMask 临时加入对角 dummy：

```python
safe_dummy = (~has_past) & (q_idx == kv_idx)
```

它只用于让 kernel 拥有一个可执行位置，不属于数学 attention。进入 online-softmax merge 前，空历史位置会被强制替换为：

$$
O_t^P=0,
$$

$$
L_t^P=-\infty.
$$

因此：

$$
w_t^P=0,
\qquad
w_t^{\mathrm{self}}=1.
$$

dummy 对最终输出没有贡献。

代码同时设置：

```python
kernel_options={"ROWS_GUARANTEED_SAFE": False}
```

这是针对 PyTorch 2.7.1 FlexAttention 的实际回归保护。真实 Qwen3 shape $T=116$、$H_Q=16$、$H_{KV}=8$、$d_h=128$ 下，即使 mask 提供了 dummy diagonal，将该提示设为 `True` 仍可能产生 NaN。

## 8. 边界测试一：没有可读历史

新增测试：

```text
test_local_shadow_degenerates_to_local_self_with_no_readable_past
```

测试配置为：

```text
sink_size = 0
window_size = 1
```

由于历史要求 $p_j<p_t$，而 recent-window 条件要求：

$$
p_j\ge p_t-W+1=p_t,
$$

两者无法同时成立，因此：

$$
\mathcal{P}_t=\varnothing.
$$

代入合并公式：

$$
L_t=\operatorname{logaddexp}(-\infty,s_t^{\mathrm{self}})
=s_t^{\mathrm{self}},
$$

$$
O_t^L=V_t^L.
$$

测试直接断言：

```python
torch.testing.assert_close(actual_output, local_value_by_query_head)
torch.testing.assert_close(actual_lse, self_score)
```

这个测试能够发现：

- safe dummy 被错误保留；
- 空历史产生 NaN；
- 当前 Local self 被遗漏；
- GQA KV 展开错误；
- 空集合的 LSE 或 online-softmax 合并错误。

## 9. 边界测试二：Local window 覆盖全部历史

新增测试：

```text
test_local_shadow_matches_full_when_window_covers_complete_history
```

测试使用：

```text
sequence_length = 16
router_window_size = 64
router_sink_size = 0
```

因为 $W$ 大于整个序列长度，所以对任意位置 $t$：

$$
\mathcal{P}_t=\{0,1,\ldots,t-1\}.
$$

再加入当前 Local self：

$$
\mathcal{P}_t\cup\{t\}=\{0,1,\ldots,t\}=\mathcal{F}_t.
$$

### 9.1 第一层

两条流初始相同：

$$
h^{F,0}=h^{L,0}.
$$

因为投影参数相同，所以：

$$
Q^{F,0}=Q^{L,0},
\qquad
K^{F,0}=K^{L,0},
\qquad
V^{F,0}=V^{L,0}.
$$

Local 的“Full 历史 + Local 当前”此时等价于 Full 的完整 causal K/V 集合，因此两条 attention 输出应相同。

### 9.2 层间归纳

假设第 $\ell$ 层输入满足：

$$
h^{F,\ell}=h^{L,\ell}.
$$

相同的 Norm、QKV 投影、等价 attention 集合、残差和 MLP 会得到：

$$
h^{F,\ell+1}=h^{L,\ell+1}.
$$

因此理论上所有层都应保持一致。

实际测试允许少量数值误差：

```python
torch.testing.assert_close(
    outputs.local_hidden_states.float(),
    outputs.full_hidden_states.float(),
    rtol=2e-2,
    atol=2e-2,
)
```

并要求最终 vocabulary 分布的差异满足：

$$
\max_t D_{\mathrm{KL}}(p_t^F\Vert p_t^L)<10^{-3}.
$$

tiny 测试中的 Full 路径使用 eager attention，Local 路径使用 FlexAttention 加 FP32 merge，因此采用近似相等而不是 bitwise equality。真实训练时 Full 路径使用 FlashAttention 2。

这个测试能够发现：

- Local window 的 off-by-one；
- 当前 token 被遗漏；
- 当前 Full self 和 Local self 被重复计入；
- online-softmax 分母错误；
- 两条流的 residual 或 MLP 推进不一致；
- Local 在完整窗口下不能退化为 Full。

## 10. 每层如何推进

Attention 后，两条流分别执行残差更新：

$$
\widetilde h_t^{F,\ell}
=h_t^{F,\ell}+O_t^{F,\ell},
$$

$$
\widetilde h_t^{L,\ell}
=h_t^{L,\ell}+O_t^{L,\ell}.
$$

然后复用同一个冻结 MLP：

$$
h_t^{F,\ell+1}
=\widetilde h_t^{F,\ell}
+\operatorname{MLP}\!\left(\operatorname{Norm}(\widetilde h_t^{F,\ell})\right),
$$

$$
h_t^{L,\ell+1}
=\widetilde h_t^{L,\ell}
+\operatorname{MLP}\!\left(\operatorname{Norm}(\widetilde h_t^{L,\ell})\right).
$$

Local hidden state 会沿模型深度传播，但每一层的历史 K/V 仍来自 Full stream。它不是一条把历史 Local K/V 持续写回 cache 的独立生成轨迹。

## 11. 与原有测试的关系

`de22fa0c` 新增的是两个边界测试。它们建立在此前已有测试之上：

- FP32 online-softmax merge 与 dense reference 一致；
- sink、recent window、padding、packed reset 和 GQA 与 dense reference 一致；
- PyTorch 2.7.1 的 $T=116$ unsafe-row NaN 回归；
- tiny CUDA forward、backward、loss、logit、target、KL 和梯度均为有限值。

因此测试体系形成三层证据：

1. 局部公式：online-softmax 与 dense 数学参考一致；
2. mask 结构：实际 Flex BlockMask 与 dense mask 一致；
3. 端到端不变量：空历史和完整历史两个极限都满足预期。

## 12. 这个 commit 没有证明什么

以下内容不属于 `de22fa0c` 的证明范围：

- Router 是否已经学会准确选择 Full/Local；
- 长期 mixed-route rollout 是否稳定；
- generation 阶段是否能动态维护 KV-cache；
- Local 路由是否带来实际吞吐收益；
- 10-step bootstrap 是否已经收敛。

当前实现仍然是 Always-Full parent 下的 one-step Local counterfactual oracle，且 `use_cache=False`。动态路由解码和 KV-cache 更新属于后续阶段。

## 13. 代码索引

| 内容 | 位置 |
|---|---|
| Local past BlockMask | `veomni/models/transformers/qwen3_router/modeling_qwen3_router.py:create_router_past_block_mask` |
| FP32 online-softmax merge | `veomni/models/transformers/qwen3_router/modeling_qwen3_router.py:online_softmax_merge_local_self` |
| Full/Local attention | `veomni/models/transformers/qwen3_router/modeling_qwen3_router.py:Qwen3RouterAttention` |
| 层间双流推进 | `veomni/models/transformers/qwen3_router/modeling_qwen3_router.py:Qwen3RouterDecoderLayer` |
| Attention tests | `tests/models/test_qwen3_router.py` |

## 14. 一句话结论

`de22fa0c` 通过“空历史必须等于 Local self”和“完整历史必须等于 Full”两个数学极限，把 Local attention 的边界行为固定下来；它验证的是实现语义，而不是新增模型结构。
