import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .masks import anchor_rows, build_visibility_mask
from .qwen_masking import make_position_ids, visibility_to_qwen_mask


IGNORE_INDEX = -100


def _valid_block_ids(attention_mask: torch.Tensor, block_size: int) -> torch.Tensor:
    valid = attention_mask.bool()
    valid_ordinals = valid.to(torch.long).cumsum(dim=1) - 1
    block_ids = torch.div(torch.clamp(valid_ordinals, min=0), block_size, rounding_mode="floor")
    return torch.where(valid, block_ids, torch.full_like(block_ids, -1))


def _repeat_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    batch, seq_len = attention_mask.shape
    base = torch.arange(seq_len, dtype=torch.long, device=attention_mask.device).view(1, -1).expand(batch, -1)
    return torch.cat([base, base], dim=1).clone()


def _to_1d_long_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().clone().to(torch.long)
    else:
        tensor = torch.tensor(value, dtype=torch.long)
    if tensor.dim() != 1:
        tensor = tensor.reshape(-1)
    return tensor


def _pad_1d(values: list[torch.Tensor], pad_value: int, max_length: int) -> torch.Tensor:
    padded = torch.full((len(values), max_length), pad_value, dtype=torch.long)
    for row, value in enumerate(values):
        length = min(value.numel(), max_length)
        if length:
            padded[row, :length] = value[:length]
    return padded


@dataclass
class ReAnchorCollator:
    mode: str
    max_seq_len: int
    pad_token_id: int
    block_size: int = 32
    anchor_policy: str = "first_valid_token"
    anchor_index: int = 0
    mask_token_id: int | None = 151643
    noise_prob_low: float = 0.3
    noise_prob_high: float = 0.8
    force_one_mask: bool = True
    deterministic_noising: bool = True
    ignore_index: int = IGNORE_INDEX
    use_qwen_mask_dict: bool = True
    mask_dtype: str = "float32"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.mode not in {"ar", "bd", "reanchor"}:
            raise ValueError(f"Unsupported mode: {self.mode}")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.mode in {"bd", "reanchor"} and self.mask_token_id is None:
            raise ValueError("mask_token_id is required for bd/reanchor modes")
        if not (0.0 <= self.noise_prob_low <= self.noise_prob_high <= 1.0):
            raise ValueError("noise probabilities must satisfy 0 <= low <= high <= 1")
        self.generator = torch.Generator()
        self.generator.manual_seed(int(self.seed))

    @property
    def torch_mask_dtype(self) -> torch.dtype:
        if self.mask_dtype == "flex_block_mask":
            raise ValueError("flex_block_mask does not have a torch dtype")
        if self.mask_dtype == "float32":
            return torch.float32
        if self.mask_dtype == "bfloat16":
            return torch.bfloat16
        if self.mask_dtype == "float16":
            return torch.float16
        raise ValueError(f"Unsupported mask_dtype: {self.mask_dtype}")

    def _row_generator(self, labels: torch.Tensor, attention_mask: torch.Tensor, row: int) -> torch.Generator:
        if not self.deterministic_noising:
            return self.generator

        row_labels = labels[row].detach().cpu().contiguous()
        row_attention = attention_mask[row].detach().cpu().contiguous()
        hasher = hashlib.sha256()
        hasher.update(str(int(self.seed)).encode("utf-8"))
        hasher.update(row_labels.numpy().tobytes())
        hasher.update(row_attention.numpy().tobytes())
        seed = int.from_bytes(hasher.digest()[:8], byteorder="little", signed=False)
        generator = torch.Generator()
        generator.manual_seed(seed % (2**63 - 1))
        return generator

    def _sample_target_mask(
        self,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
        exclude_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eligible = (labels != self.ignore_index) & attention_mask.bool()
        if exclude_mask is not None:
            eligible &= ~exclude_mask.bool()
        target_mask = torch.zeros_like(eligible)
        if self.mode == "ar":
            return target_mask

        for row in range(eligible.size(0)):
            row_eligible = eligible[row]
            if not row_eligible.any():
                continue
            generator = self._row_generator(labels, attention_mask, row)
            if self.noise_prob_low == self.noise_prob_high:
                prob = self.noise_prob_low
            else:
                span = self.noise_prob_high - self.noise_prob_low
                prob = self.noise_prob_low + span * torch.rand((), generator=generator).item()
            sampled = torch.rand(row_eligible.shape, generator=generator) < prob
            sampled &= row_eligible
            if self.force_one_mask and not sampled.any():
                candidates = torch.nonzero(row_eligible, as_tuple=False).flatten()
                chosen = candidates[torch.randint(candidates.numel(), (1,), generator=generator).item()]
                sampled[chosen] = True
            target_mask[row] = sampled
        return target_mask

    def _prepare_features(self, features: Sequence[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = [_to_1d_long_tensor(feature["input_ids"])[: self.max_seq_len] for feature in features]
        max_length = min(self.max_seq_len, max((ids.numel() for ids in input_ids), default=0))
        if max_length <= 0:
            raise ValueError("Cannot collate an empty batch")

        attention_values = []
        label_values = []
        for feature, ids in zip(features, input_ids):
            if "attention_mask" in feature:
                attention = _to_1d_long_tensor(feature["attention_mask"])[: self.max_seq_len]
            else:
                attention = torch.ones_like(ids)
            if "labels" in feature:
                labels = _to_1d_long_tensor(feature["labels"])[: self.max_seq_len]
            else:
                labels = ids.clone()
            attention_values.append(attention)
            label_values.append(labels)

        input_batch = _pad_1d(input_ids, self.pad_token_id, max_length)
        attention_batch = _pad_1d(attention_values, 0, max_length)
        labels_batch = _pad_1d(label_values, self.ignore_index, max_length)
        return input_batch, attention_batch, labels_batch

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        clean_input_ids, attention_mask, labels = self._prepare_features(features)

        if self.mode == "ar":
            target_mask = torch.zeros_like(labels, dtype=torch.bool)
            # The trainer computes logits[:, :-1] against labels[:, 1:].
            labels[:, 0] = self.ignore_index
            input_ids = clean_input_ids
            noisy_input_ids = clean_input_ids.clone()
            position_ids = make_position_ids(attention_mask)
        else:
            anchors = anchor_rows(attention_mask, self.block_size, self.anchor_policy, self.anchor_index)
            target_mask = self._sample_target_mask(labels, attention_mask, exclude_mask=anchors)
            noisy_input_ids = torch.where(
                target_mask,
                torch.full_like(clean_input_ids, int(self.mask_token_id)),
                clean_input_ids,
            )
            labels = torch.where(target_mask, clean_input_ids, torch.full_like(labels, self.ignore_index))
            input_ids = torch.cat([noisy_input_ids, clean_input_ids], dim=1)
            position_ids = _repeat_position_ids(attention_mask)

        if self.use_qwen_mask_dict and self.mask_dtype == "flex_block_mask":
            qwen_attention_mask = None
        else:
            visibility = build_visibility_mask(
                mode=self.mode,
                attention_mask=attention_mask,
                block_size=self.block_size,
                anchor_policy=self.anchor_policy,
                anchor_index=self.anchor_index,
            )

            if self.use_qwen_mask_dict:
                qwen_attention_mask: dict[str, torch.Tensor] | torch.Tensor | None = visibility_to_qwen_mask(
                    visibility,
                    dtype=self.torch_mask_dtype,
                )
            else:
                qwen_attention_mask = None

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "qwen_attention_mask": qwen_attention_mask,
            "position_ids": position_ids,
            "labels": labels,
            "clean_input_ids": clean_input_ids,
            "noisy_input_ids": noisy_input_ids,
            "target_mask": target_mask,
            "block_ids": _valid_block_ids(attention_mask, self.block_size),
        }
