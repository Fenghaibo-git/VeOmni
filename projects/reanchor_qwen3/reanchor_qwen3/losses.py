import torch
import torch.nn.functional as F


IGNORE_INDEX = -100


def _cross_entropy_or_zero(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    valid = labels != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    vocab_size = logits.size(-1)
    return F.cross_entropy(
        logits.reshape(-1, vocab_size).float(),
        labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )


def autoregressive_next_token_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    if logits.size(1) < 2:
        return logits.sum() * 0.0
    return _cross_entropy_or_zero(logits[:, :-1, :], labels[:, 1:], ignore_index)


def same_position_denoising_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    return _cross_entropy_or_zero(logits, labels, ignore_index)


def count_effective_targets(labels: torch.Tensor, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    return (labels != ignore_index).sum()
