import torch

from .masks import anchor_rows, visibility_to_additive_mask

FLEX_BLOCK_SIZE = 128


def make_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.dim() != 2:
        raise ValueError(f"attention_mask must be [batch, seq], got {tuple(attention_mask.shape)}")
    position_ids = attention_mask.to(torch.long).cumsum(dim=1) - 1
    return torch.clamp(position_ids, min=0)


def visibility_to_qwen_mask(
    visibility: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    additive = visibility_to_additive_mask(visibility, dtype=dtype)
    return {
        "full_attention": additive,
        "sliding_attention": additive,
    }


def build_qwen_flex_block_mask(
    mode: str,
    attention_mask: torch.Tensor,
    block_size: int = 32,
    anchor_policy: str = "first_valid_token",
    anchor_index: int = 0,
):
    """Build a Qwen attention-mask dict backed by torch flex-attention BlockMask."""
    try:
        from torch.nn.attention.flex_attention import create_block_mask
    except ImportError as exc:
        raise ImportError("mask_dtype='flex_block_mask' requires torch.nn.attention.flex_attention.") from exc

    if attention_mask.dim() != 2:
        raise ValueError(f"attention_mask must be [batch, seq], got {tuple(attention_mask.shape)}")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    valid = attention_mask.to(torch.bool)
    batch_size, seq_len = valid.shape

    if mode == "ar":

        def ar_mask(batch_idx, head_idx, q_idx, kv_idx):
            del head_idx
            return valid[batch_idx, q_idx] & valid[batch_idx, kv_idx] & (kv_idx <= q_idx)

        block_mask = create_block_mask(
            ar_mask,
            B=batch_size,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=attention_mask.device,
            BLOCK_SIZE=FLEX_BLOCK_SIZE,
        )
        return {"full_attention": block_mask, "sliding_attention": block_mask}

    if mode not in {"bd", "reanchor"}:
        raise ValueError(f"Unsupported mask mode for flex block mask: {mode}")

    anchors = None
    if mode == "reanchor":
        anchors = anchor_rows(attention_mask, block_size, anchor_policy, anchor_index)

    full_len = seq_len * 2

    def bd_mask(batch_idx, head_idx, q_idx, kv_idx):
        del head_idx
        q_source = q_idx % seq_len
        kv_source = kv_idx % seq_len
        q_is_noisy = q_idx < seq_len
        kv_is_noisy = kv_idx < seq_len
        q_block = q_source // block_size
        kv_block = kv_source // block_size
        valid_pair = valid[batch_idx, q_source] & valid[batch_idx, kv_source]

        noisy_to_noisy = q_is_noisy & kv_is_noisy & (q_block == kv_block)
        noisy_to_clean = q_is_noisy & (~kv_is_noisy) & (q_block > kv_block)
        clean_to_clean = (~q_is_noisy) & (~kv_is_noisy) & (q_block >= kv_block)
        visible = valid_pair & (noisy_to_noisy | noisy_to_clean | clean_to_clean)

        if anchors is None:
            return visible
        anchor_row = anchors[batch_idx, q_source]
        return torch.where(anchor_row, q_idx == kv_idx, visible)

    block_mask = create_block_mask(
        bd_mask,
        B=batch_size,
        H=None,
        Q_LEN=full_len,
        KV_LEN=full_len,
        device=attention_mask.device,
        BLOCK_SIZE=FLEX_BLOCK_SIZE,
    )
    return {"full_attention": block_mask, "sliding_attention": block_mask}
