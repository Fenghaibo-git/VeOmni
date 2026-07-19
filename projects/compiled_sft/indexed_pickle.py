"""Mapping dataset for indexed, concatenated pickle SFT records.

Each record in ``data.bin`` is a pickled dictionary containing one-dimensional
``tokens`` (int32) and ``loss_mask`` (float16) arrays.  ``index.npz`` stores the
byte ``offsets`` and ``sizes`` for those records.
"""

from __future__ import annotations

import operator
import os
import pickle
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from veomni.data.data_transform import DATA_TRANSFORM_REGISTRY
from veomni.data.dataset import DATASET_REGISTRY, MappingDataset
from veomni.utils.constants import IGNORE_INDEX


COMPILED_DATASET_NAME = "compiled_pickle_mapping"
COMPILED_DATA_TYPE = "compiled_sft"


class IndexedPickleValidationError(ValueError):
    """Raised when the index, binary file, or a decoded record is invalid."""


def _resolve_paths(train_path: str) -> tuple[Path, Path]:
    path = Path(train_path).expanduser()
    data_path = path / "data.bin" if path.is_dir() else path
    index_path = data_path.parent / "index.npz"

    if not data_path.is_file():
        raise FileNotFoundError(f"Compiled SFT data file does not exist: {data_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Compiled SFT index file does not exist: {index_path}")
    return data_path, index_path


def _load_and_validate_index(index_path: Path, data_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    try:
        with np.load(index_path, allow_pickle=False) as index:
            missing = {"offsets", "sizes"}.difference(index.files)
            if missing:
                raise IndexedPickleValidationError(
                    f"Index {index_path} is missing required arrays: {sorted(missing)}"
                )
            offsets = np.asarray(index["offsets"])
            sizes = np.asarray(index["sizes"])
    except IndexedPickleValidationError:
        raise
    except Exception as exc:
        raise IndexedPickleValidationError(f"Cannot read compiled SFT index {index_path}: {exc}") from exc

    if offsets.ndim != 1 or sizes.ndim != 1:
        raise IndexedPickleValidationError("Index offsets and sizes must both be one-dimensional arrays")
    if len(offsets) != len(sizes):
        raise IndexedPickleValidationError(
            f"Index offsets/sizes length mismatch: {len(offsets)} != {len(sizes)}"
        )
    if len(offsets) == 0:
        raise IndexedPickleValidationError("Compiled SFT index contains no records")
    if not np.issubdtype(offsets.dtype, np.integer) or not np.issubdtype(sizes.dtype, np.integer):
        raise IndexedPickleValidationError(
            f"Index offsets/sizes must be integer arrays, got {offsets.dtype} and {sizes.dtype}"
        )

    py_offsets = [int(value) for value in offsets]
    py_sizes = [int(value) for value in sizes]
    if py_offsets[0] != 0:
        raise IndexedPickleValidationError(f"Index must start at byte 0, got first offset {py_offsets[0]}")

    expected_offset = 0
    for record_idx, (offset, size) in enumerate(zip(py_offsets, py_sizes)):
        if size <= 0:
            raise IndexedPickleValidationError(f"Index record {record_idx} has non-positive size {size}")
        if offset != expected_offset:
            raise IndexedPickleValidationError(
                f"Index is not contiguous at record {record_idx}: expected offset {expected_offset}, got {offset}"
            )
        expected_offset = offset + size

    file_size = data_path.stat().st_size
    if expected_offset > file_size:
        raise IndexedPickleValidationError(
            "data.bin is incomplete (it may still be being copied): "
            f"index expects {expected_offset} bytes, but the current file has {file_size} bytes"
        )
    if expected_offset < file_size:
        raise IndexedPickleValidationError(
            f"Index ends at byte {expected_offset}, but data.bin has {file_size} bytes; "
            "the index is stale or data.bin has trailing bytes"
        )

    max_intp = np.iinfo(np.intp).max
    if expected_offset > max_intp:
        raise IndexedPickleValidationError(
            f"data.bin size {expected_offset} exceeds this platform's addressable memmap range {max_intp}"
        )
    return np.asarray(py_offsets, dtype=np.intp), np.asarray(py_sizes, dtype=np.intp), file_size


class IndexedPickleDataset(Dataset):
    """Random-access dataset backed by a lazily opened uint8 memmap."""

    def __init__(self, train_path: str):
        self._data: Optional[np.memmap] = None
        self.data_path, self.index_path = _resolve_paths(train_path)
        self.offsets, self.sizes, self._validated_file_size = _load_and_validate_index(
            self.index_path, self.data_path
        )

    def __len__(self) -> int:
        return len(self.offsets)

    def _get_memmap(self) -> np.memmap:
        current_size = self.data_path.stat().st_size
        if current_size != self._validated_file_size:
            raise IndexedPickleValidationError(
                "data.bin changed after index validation (it may still be being copied): "
                f"validated {self._validated_file_size} bytes, now {current_size} bytes"
            )
        if self._data is None:
            self._data = np.memmap(self.data_path, mode="r", dtype=np.uint8)
        return self._data

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        try:
            index = operator.index(index)
        except TypeError as exc:
            raise TypeError(f"Dataset index must be an integer, got {type(index).__name__}") from exc
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index {index} is out of range for {len(self)} records")

        offset = int(self.offsets[index])
        size = int(self.sizes[index])
        try:
            record = pickle.loads(self._get_memmap()[offset : offset + size])
        except Exception as exc:
            raise IndexedPickleValidationError(
                f"Cannot unpickle compiled SFT record {index} at byte range [{offset}, {offset + size}): {exc}"
            ) from exc

        if not isinstance(record, dict):
            raise IndexedPickleValidationError(
                f"Compiled SFT record {index} must be a dict, got {type(record).__name__}"
            )
        missing = {"tokens", "loss_mask"}.difference(record)
        if missing:
            raise IndexedPickleValidationError(
                f"Compiled SFT record {index} is missing required fields: {sorted(missing)}"
            )
        tokens = record["tokens"]
        loss_mask = record["loss_mask"]
        if not isinstance(tokens, np.ndarray) or tokens.dtype != np.dtype(np.int32) or tokens.ndim != 1:
            raise IndexedPickleValidationError(
                f"Record {index} tokens must be a 1-D int32 ndarray, got "
                f"{type(tokens).__name__}, dtype={getattr(tokens, 'dtype', None)}, "
                f"shape={getattr(tokens, 'shape', None)}"
            )
        if not isinstance(loss_mask, np.ndarray) or loss_mask.dtype != np.dtype(np.float16) or loss_mask.ndim != 1:
            raise IndexedPickleValidationError(
                f"Record {index} loss_mask must be a 1-D float16 ndarray, got "
                f"{type(loss_mask).__name__}, dtype={getattr(loss_mask, 'dtype', None)}, "
                f"shape={getattr(loss_mask, 'shape', None)}"
            )
        if len(tokens) != len(loss_mask):
            raise IndexedPickleValidationError(
                f"Record {index} tokens/loss_mask length mismatch: {len(tokens)} != {len(loss_mask)}"
            )
        if len(tokens) == 0:
            raise IndexedPickleValidationError(f"Compiled SFT record {index} is empty")
        if np.any(tokens < 0):
            raise IndexedPickleValidationError(f"Record {index} contains a negative token id")
        if not np.all(np.isfinite(loss_mask)):
            raise IndexedPickleValidationError(f"Record {index} loss_mask contains NaN or infinity")
        if not np.all((loss_mask == 0) | (loss_mask == 1)):
            raise IndexedPickleValidationError(f"Record {index} loss_mask must contain only 0/1 values")
        return {"tokens": tokens, "loss_mask": loss_mask}

    def close(self) -> None:
        if getattr(self, "_data", None) is not None:
            mmap = getattr(self._data, "_mmap", None)
            if mmap is not None:
                mmap.close()
            self._data = None

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_data"] = None
        return state

    def __del__(self) -> None:
        self.close()


@DATA_TRANSFORM_REGISTRY.register(COMPILED_DATA_TYPE)
def process_compiled_sft_example(
    example: Dict[str, np.ndarray],
    max_seq_len: int,
    **kwargs: Any,
) -> list[Dict[str, torch.Tensor]]:
    """Convert a compiled record to VeOmni's one-to-N text SFT format."""

    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

    tokens = example["tokens"]
    loss_mask = example["loss_mask"]
    tokenizer = kwargs.get("tokenizer")
    if tokenizer is not None and len(tokens) and int(tokens.max()) >= len(tokenizer):
        raise IndexedPickleValidationError(
            f"Compiled SFT token id {int(tokens.max())} is outside tokenizer size {len(tokenizer)}"
        )
    start = max(0, len(tokens) - max_seq_len)
    input_ids = torch.from_numpy(tokens[start:].astype(np.int64, copy=True))
    retained_loss_mask = torch.from_numpy(loss_mask[start:].copy())
    labels = input_ids.clone()
    labels[retained_loss_mask <= 0] = IGNORE_INDEX
    # Causal-LM loss predicts token i from token i-1, so the first retained
    # token has no in-window predecessor after left truncation.  Mask it here
    # so VeOmni's pre-shift loss-token accounting matches the tokens that
    # actually participate in cross entropy.
    labels[0] = IGNORE_INDEX
    if not torch.any(labels[1:] != IGNORE_INDEX):
        raise IndexedPickleValidationError(
            "Compiled SFT record has no usable causal-LM supervision after the configured truncation"
        )

    return [
        {
            "input_ids": input_ids.to(dtype=torch.long),
            "attention_mask": torch.ones(input_ids.shape, dtype=torch.long),
            "labels": labels.to(dtype=torch.long),
        }
    ]


@DATASET_REGISTRY.register(COMPILED_DATASET_NAME)
def build_compiled_pickle_dataset(
    train_path: str,
    transform: Optional[Callable] = None,
    source_name: Optional[str] = None,
    **kwargs: Any,
) -> Dataset:
    """Build a mapping-style wrapper so VeOmni computes DP steps from length."""

    del kwargs
    data = IndexedPickleDataset(train_path)
    if transform is not None:
        transform = partial(transform, source_name=source_name)
    return MappingDataset(data=data, transform=transform)
