from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten(f"{prefix}.{key}" if prefix else key, child, out)
    else:
        out[prefix] = value


def load_flat_config(path: str | Path) -> dict[str, Any]:
    with open(path) as handle:
        config = yaml.safe_load(handle) or {}
    flat: dict[str, Any] = {}
    _flatten("", config, flat)
    return flat


def diff_config_paths(left_path: str | Path, right_path: str | Path) -> dict[str, tuple[Any, Any]]:
    left = load_flat_config(left_path)
    right = load_flat_config(right_path)
    diff: dict[str, tuple[Any, Any]] = {}
    for key in sorted(left.keys() | right.keys()):
        if left.get(key) != right.get(key):
            diff[key] = (left.get(key), right.get(key))
    return diff


def assert_only_reanchor_mode_diff(left_path: str | Path, right_path: str | Path) -> None:
    diff = diff_config_paths(left_path, right_path)
    allowed = {"reanchor.mode", "train.checkpoint.output_dir"}
    unexpected = sorted(set(diff) - allowed)
    if unexpected:
        formatted = "\n".join(f"{key}: {diff[key][0]!r} != {diff[key][1]!r}" for key in unexpected)
        raise AssertionError(f"Unexpected BD/ReAnchor config differences:\n{formatted}")
    if diff.get("reanchor.mode") != ("bd", "reanchor"):
        raise AssertionError(f"Expected reanchor.mode diff ('bd', 'reanchor'), got {diff.get('reanchor.mode')!r}")
