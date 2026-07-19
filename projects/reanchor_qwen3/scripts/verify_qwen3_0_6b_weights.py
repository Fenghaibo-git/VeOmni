#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer


def _is_lfs_pointer(path: Path) -> bool:
    if not path.exists() or path.stat().st_size > 1024:
        return False
    try:
        head = path.read_text(errors="ignore")[:128]
    except UnicodeDecodeError:
        return False
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def verify_model_dir(model_dir: Path) -> None:
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    if getattr(config, "model_type", None) != "qwen3":
        raise ValueError(f"Expected model_type=qwen3, got {getattr(config, 'model_type', None)!r}")
    hidden_size = getattr(config, "hidden_size", None)
    layers = getattr(config, "num_hidden_layers", None)
    if hidden_size != 1024 or layers != 28:
        raise ValueError(f"Expected Qwen3-0.6B shape hidden_size=1024/layers=28, got {hidden_size}/{layers}")

    AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    safetensor_path = model_dir / "model.safetensors"
    if _is_lfs_pointer(safetensor_path):
        raise RuntimeError(f"{safetensor_path} is a Git LFS pointer, not real weights")
    if not safetensor_path.exists():
        raise FileNotFoundError(f"Missing {safetensor_path}")

    with safe_open(safetensor_path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    if not keys:
        raise RuntimeError(f"{safetensor_path} contains no tensors")
    print(f"OK: {model_dir} has qwen3 config/tokenizer and {len(keys)} tensors in model.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    verify_model_dir(args.model_dir)


if __name__ == "__main__":
    main()
