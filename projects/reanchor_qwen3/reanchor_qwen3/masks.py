from typing import Literal

import torch


MaskMode = Literal["ar", "bd", "reanchor"]
AnchorPolicy = Literal["first_valid_token", "fixed_position", "block_start_each_block", "block_end_each_block"]


def _validate_attention_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask.dim() != 2:
        raise ValueError(f"attention_mask must be [batch, seq], got {tuple(attention_mask.shape)}")
    return attention_mask.to(torch.bool)


def causal_visibility(attention_mask: torch.Tensor) -> torch.Tensor:
    valid = _validate_attention_mask(attention_mask)
    batch, seq_len = valid.shape
    positions = torch.arange(seq_len, device=valid.device)
    visible = positions.view(1, 1, seq_len) <= positions.view(1, seq_len, 1)
    visible = visible.expand(batch, -1, -1)
    return visible & valid.unsqueeze(1) & valid.unsqueeze(2)


def block_diffusion_visibility(attention_mask: torch.Tensor, block_size: int) -> torch.Tensor:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    valid = _validate_attention_mask(attention_mask)
    batch, seq_len = valid.shape
    positions = torch.arange(seq_len, device=valid.device)
    query_blocks = (positions // block_size).view(1, seq_len, 1)
    key_blocks = (positions // block_size).view(1, 1, seq_len)
    visible = key_blocks <= query_blocks
    visible = visible.expand(batch, -1, -1)
    return visible & valid.unsqueeze(1) & valid.unsqueeze(2)


def concat_block_diffusion_visibility(attention_mask: torch.Tensor, block_size: int) -> torch.Tensor:
    """dFactory-style [x_t, x_0] block-diffusion training visibility.

    Query rows and key columns are laid out as noisy half N_0..N_n-1 followed
    by clean half C_0..C_n-1. Noisy queries see their current noisy block and
    previous clean blocks. Clean queries see clean blocks up to their current
    block. Clean queries never see noisy keys.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    valid = _validate_attention_mask(attention_mask)
    batch, seq_len = valid.shape
    positions = torch.arange(seq_len, device=valid.device)
    blocks = torch.div(positions, block_size, rounding_mode="floor")

    q_blocks = blocks.view(1, seq_len, 1)
    k_blocks = blocks.view(1, 1, seq_len)
    valid_q = valid.unsqueeze(2)
    valid_k = valid.unsqueeze(1)

    noisy_to_noisy = q_blocks.eq(k_blocks) & valid_q & valid_k
    noisy_to_clean = q_blocks.gt(k_blocks) & valid_q & valid_k
    clean_to_noisy = torch.zeros_like(noisy_to_noisy)
    clean_to_clean = q_blocks.ge(k_blocks) & valid_q & valid_k

    top = torch.cat([noisy_to_noisy, noisy_to_clean], dim=2)
    bottom = torch.cat([clean_to_noisy, clean_to_clean], dim=2)
    return torch.cat([top, bottom], dim=1).expand(batch, -1, -1)


def anchor_rows(
    attention_mask: torch.Tensor,
    block_size: int,
    anchor_policy: AnchorPolicy = "first_valid_token",
    anchor_index: int = 0,
) -> torch.Tensor:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    valid = _validate_attention_mask(attention_mask)
    batch, seq_len = valid.shape
    lengths = valid.sum(dim=1, keepdim=True)
    valid_ordinals = valid.to(torch.long).cumsum(dim=1) - 1

    if anchor_policy == "first_valid_token":
        anchors = valid_ordinals.eq(0)
    elif anchor_policy == "fixed_position":
        if anchor_index < 0:
            raise ValueError("anchor_index must be non-negative")
        anchors = valid_ordinals.eq(anchor_index)
    elif anchor_policy == "block_start_each_block":
        anchors = valid_ordinals.remainder(block_size).eq(0)
    elif anchor_policy == "block_end_each_block":
        is_nominal_block_end = valid_ordinals.remainder(block_size).eq(block_size - 1)
        is_sequence_end = valid_ordinals.eq(torch.clamp(lengths - 1, min=0))
        anchors = is_nominal_block_end | is_sequence_end
    else:
        raise ValueError(f"Unsupported anchor_policy: {anchor_policy}")
    return anchors & valid


def reanchor_visibility(
    attention_mask: torch.Tensor,
    block_size: int,
    anchor_policy: AnchorPolicy = "first_valid_token",
    anchor_index: int = 0,
) -> torch.Tensor:
    bd = block_diffusion_visibility(attention_mask, block_size)
    anchors = anchor_rows(attention_mask, block_size, anchor_policy, anchor_index)
    seq_len = bd.size(-1)
    eye = torch.eye(seq_len, dtype=torch.bool, device=bd.device).unsqueeze(0)
    self_only = eye & _validate_attention_mask(attention_mask).unsqueeze(1)
    return torch.where(anchors.unsqueeze(2), self_only, bd)


def concat_reanchor_visibility(
    attention_mask: torch.Tensor,
    block_size: int,
    anchor_policy: AnchorPolicy = "first_valid_token",
    anchor_index: int = 0,
) -> torch.Tensor:
    bd = concat_block_diffusion_visibility(attention_mask, block_size)
    anchors = anchor_rows(attention_mask, block_size, anchor_policy, anchor_index)
    batch, source_len = anchors.shape
    full_len = source_len * 2
    eye = torch.eye(full_len, dtype=torch.bool, device=bd.device).unsqueeze(0).expand(batch, -1, -1)

    full_anchor_rows = torch.cat([anchors, anchors], dim=1)
    return torch.where(full_anchor_rows.unsqueeze(2), eye, bd)


def build_visibility_mask(
    mode: MaskMode,
    attention_mask: torch.Tensor,
    block_size: int = 32,
    anchor_policy: AnchorPolicy = "first_valid_token",
    anchor_index: int = 0,
) -> torch.Tensor:
    if mode == "ar":
        return causal_visibility(attention_mask)
    if mode == "bd":
        return concat_block_diffusion_visibility(attention_mask, block_size)
    if mode == "reanchor":
        return concat_reanchor_visibility(attention_mask, block_size, anchor_policy, anchor_index)
    raise ValueError(f"Unsupported mask mode: {mode}")


def visibility_to_additive_mask(
    visibility: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if visibility.dim() != 3:
        raise ValueError(f"visibility must be [batch, query, key], got {tuple(visibility.shape)}")
    if not dtype.is_floating_point:
        raise ValueError("additive mask dtype must be floating point")
    mask = torch.zeros(visibility.shape, dtype=dtype, device=visibility.device)
    mask = mask.masked_fill(~visibility, torch.finfo(dtype).min)
    return mask.unsqueeze(1)
