import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_rat import RatConfig

# 允许通过环境变量指定 RAT 源码位置，默认假设与 VeOmni 同级的 RAT 仓库
RAT_ROOT = os.environ.get(
    "RAT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "RAT")),
)
RAT_SRC = os.path.join(RAT_ROOT, "src")
if RAT_SRC not in sys.path and os.path.isdir(RAT_SRC):
    sys.path.append(RAT_SRC)

try:
    # pylint: disable=wrong-import-position
    from model.backbone.rat.rat import RAT
    from model.backbone.landmark.landmark import LandmarkBlock
    from model.backbone.rnn.rnn import RNN
    from model.backbone.cache import RATCache, RNNCache
except Exception as exc:  # pragma: no cover - import guard
    raise ImportError(
        "无法导入 RAT 依赖，请设置环境变量 RAT_ROOT 指向 RAT 仓库根目录，"
        "例如 export RAT_ROOT=/path/to/RAT"
    ) from exc


def _build_rope(seq_len: int, dim: int, base: float, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成 cos/sin 供 RAT 使用，形状 (seq_len, dim)."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    freqs = torch.einsum("i,j->ij", pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = torch.cos(emb).to(dtype=dtype)
    sin = torch.sin(emb).to(dtype=dtype)
    return cos, sin


class RATBackbone(nn.Module):
    """将多层 RAT / RNN / LandmarkBlock 叠成一个可替换的 backbone。"""

    def __init__(self, config: RatConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [
                RAT(
                    d_model=config.hidden_size,
                    num_head=config.num_attention_heads,
                    chunk_size=config.chunk_size,
                    ngroups=config.ngroups,
                    layer_id=idx,
                )
                for idx in range(config.num_hidden_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, cache: Optional[RATCache] = None, **kwargs):
        for layer in self.layers:
            hidden_states = layer(hidden_states, cache=cache, **kwargs)
        return hidden_states

    def step(self, hidden_states: torch.Tensor, cache: RATCache, **kwargs):
        for layer in self.layers:
            hidden_states = layer.step(hidden_states, cache=cache, **kwargs)
        return hidden_states


class RATForCausalLM(PreTrainedModel):
    config_class = RatConfig
    base_model_prefix = "rat"
    supports_gradient_checkpointing = False
    _no_split_modules = ["RAT"]

    def __init__(self, config: RatConfig, **kwargs):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout)
        self.backbone = RATBackbone(config)
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.use_landmark = kwargs.get("use_landmark", False)
        self.use_rnn_cell = kwargs.get("use_rnn_cell", False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _get_rope_kwargs(self, seq_len: int, device, dtype) -> Dict[str, Any]:
        d_head = self.config.hidden_size // self.config.num_attention_heads
        cos, sin = _build_rope(seq_len, d_head, self.config.rope_base, device, dtype)
        return {f"interrope_{self.config.chunk_size}": (cos, sin)}

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        cache: Optional[RATCache] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        del attention_mask  # 当前实现使用块因果，无需 token 级 mask
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.dropout(hidden_states)
        rope_kwargs = self._get_rope_kwargs(hidden_states.size(1), hidden_states.device, hidden_states.dtype)

        hidden_states = self.backbone(hidden_states, cache=cache, **rope_kwargs)
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    @torch.no_grad()
    def rat_step(
        self,
        input_ids: torch.LongTensor,
        cache: RATCache,
        seq_start: int,
        **kwargs,
    ) -> torch.Tensor:
        """单步推理接口，封装 RAT 的 cache 逻辑。"""
        rope_kwargs = self._get_rope_kwargs(seq_start + input_ids.size(1), input_ids.device, self.lm_head.weight.dtype)
        cache.set_seq(seq_start)
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.backbone.step(hidden_states, cache=cache, **rope_kwargs)
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits

    def build_rat_cache(self, batch_size: int, max_seq_len: int) -> RATCache:
        """构建块级 cache，用于 rat_step 推理。"""
        max_num_chunk = math.ceil(max_seq_len / self.config.chunk_size)
        d_head = self.config.hidden_size // self.config.num_attention_heads
        cache = RATCache(
            batch_size,
            max_num_chunk,
            self.config.chunk_size,
            self.config.num_attention_heads,
            d_head,
            self.config.hidden_size,
            num_layer=self.config.num_hidden_layers,
            dtype=self.lm_head.weight.dtype,
            device=self.lm_head.weight.device,
        )
        return cache

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # 不使用 past_key_values，按全序列重算
        return {"input_ids": input_ids, "use_cache": False}


# 供 ModelRegistry 发现
ModelClass = RATForCausalLM

