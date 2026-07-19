from dataclasses import dataclass, field
from typing import Literal, Optional

from veomni.arguments import VeOmniArguments


@dataclass
class ReAnchorTaskConfig:
    mode: Literal["ar", "bd", "reanchor"] = field(
        default="ar",
        metadata={"help": "Training objective: autoregressive, block diffusion, or ReAnchor."},
    )
    block_size: int = field(default=32, metadata={"help": "Block size for BD/ReAnchor visibility."})
    bd_training_style: Literal["concat_xt_x0", "single_view_debug"] = field(
        default="concat_xt_x0",
        metadata={"help": "BD/ReAnchor dataflow. Reviewer-facing runs should use concat_xt_x0."},
    )
    same_token_labels: bool = field(
        default=True,
        metadata={"help": "Use same-position denoising labels for BD/ReAnchor."},
    )
    view_layout: Literal["noisy_then_clean"] = field(
        default="noisy_then_clean",
        metadata={"help": "Layout of concat BD input views."},
    )
    maskable_region: Literal["answer_only"] = field(
        default="answer_only",
        metadata={"help": "Only completion/answer label positions are eligible for noising."},
    )
    anchor_policy: Literal["first_valid_token", "fixed_position", "block_start_each_block", "block_end_each_block"] = field(
        default="first_valid_token",
        metadata={"help": "Anchor-row policy. Main experiments should use first_valid_token."},
    )
    anchor_index: int = field(
        default=0,
        metadata={"help": "0-based valid-token index used when anchor_policy=fixed_position."},
    )
    anchor_position: Optional[Literal["block_start", "block_end"]] = field(
        default=None,
        metadata={"help": "Deprecated alias. block_start maps to first_valid_token; block_end maps to block_end_each_block."},
    )
    noise_prob_low: float = field(default=0.3, metadata={"help": "Lower bound for denoising mask probability."})
    noise_prob_high: float = field(default=0.8, metadata={"help": "Upper bound for denoising mask probability."})
    mask_token_id: Optional[int] = field(
        default=151643,
        metadata={"help": "Token used to replace noised target tokens for BD/ReAnchor."},
    )
    force_one_mask: bool = field(
        default=True,
        metadata={"help": "Force at least one noised eligible target token per example when possible."},
    )
    deterministic_noising: bool = field(
        default=True,
        metadata={"help": "Derive denoising RNG from seed and row content for BD/ReAnchor paired audits."},
    )
    use_qwen_mask_dict: bool = field(
        default=True,
        metadata={"help": "Pass Qwen3's custom attention mask as a full/sliding attention dict."},
    )
    mask_dtype: Literal["float32", "bfloat16", "float16", "flex_block_mask"] = field(
        default="float32",
        metadata={"help": "Floating dtype used for additive attention masks."},
    )

    def __post_init__(self) -> None:
        if self.anchor_position is not None:
            if self.anchor_position == "block_start":
                self.anchor_policy = "first_valid_token"
            elif self.anchor_position == "block_end":
                self.anchor_policy = "block_end_each_block"
            self.anchor_position = None
        if self.block_size <= 0:
            raise ValueError("reanchor.block_size must be positive")
        if self.mode in {"bd", "reanchor"} and self.bd_training_style != "concat_xt_x0":
            raise ValueError("Reviewer-facing BD/ReAnchor requires reanchor.bd_training_style='concat_xt_x0'.")
        if self.mode in {"bd", "reanchor"} and not self.same_token_labels:
            raise ValueError("BD/ReAnchor requires same-position denoising labels.")
        if self.anchor_index < 0:
            raise ValueError("reanchor.anchor_index must be non-negative")
        if not (0.0 <= self.noise_prob_low <= self.noise_prob_high <= 1.0):
            raise ValueError("noise probabilities must satisfy 0 <= low <= high <= 1")
        if self.mode in {"bd", "reanchor"} and self.mask_token_id is None:
            raise ValueError("reanchor.mask_token_id is required for bd/reanchor")


@dataclass
class ReAnchorArguments(VeOmniArguments):
    reanchor: ReAnchorTaskConfig = field(default_factory=ReAnchorTaskConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reanchor.mode in {"bd", "reanchor"} and self.train.dyn_bsz:
            raise ValueError("BD/ReAnchor requires train.dyn_bsz=false because masks are not pack-aware.")
