from typing import Optional

from transformers import AutoConfig, PretrainedConfig


class RatConfig(PretrainedConfig):
    model_type = "rat"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 1024,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 8,
        chunk_size: int = 64,
        ngroups: int = 2,
        max_position_embeddings: int = 2048,
        hidden_dropout: float = 0.0,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        use_cache: bool = False,
        rope_base: float = 10000.0,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=False,
            use_cache=use_cache,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.chunk_size = chunk_size
        self.ngroups = ngroups
        self.max_position_embeddings = max_position_embeddings
        self.hidden_dropout = hidden_dropout
        self.rope_base = rope_base
        self.initializer_range = initializer_range
        # 供 ModelRegistry 识别
        self.architectures = ["RATForCausalLM"]


# 注册到 AutoConfig，便于 config.json 直接加载
try:
    AutoConfig.register("rat", RatConfig)
except ValueError:
    # already registered in this process
    pass

