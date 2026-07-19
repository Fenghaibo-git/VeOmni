#!/usr/bin/env python3
"""Verify one VeOmni DCP checkpoint against its Hugging Face export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# The script directory also contains a small ``tests`` package.  Put the
# repository root first so this resolves VeOmni/tests/checkpoints explicitly.
VEOMNI_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VEOMNI_ROOT))

from tests.checkpoints.checkpoint_verification_utils import (
    verify_dcp_to_hf_conversion,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def file_fingerprint(path: Path, *, include_sha256: bool) -> dict[str, object]:
    fingerprint: dict[str, object] = {
        "path": path.name,
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
    }
    if include_sha256:
        fingerprint["sha256"] = sha256_file(path)
    return fingerprint


def hf_weight_paths(hf: Path) -> list[Path]:
    index_path = hf / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        names = sorted(set(index.get("weight_map", {}).values()))
        if not names:
            raise SystemExit(f"HF weight index has an empty weight_map: {index_path}")
        paths = []
        for name in names:
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise SystemExit(f"Unsafe HF weight path in index: {name}")
            paths.append(hf / relative)
    else:
        paths = [hf / "model.safetensors"]
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"HF weight shard missing or empty: {path}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load one DCP checkpoint independently, cast its model tensors to "
            "BF16, and require exact equality with the HF safetensors export."
        )
    )
    parser.add_argument("--run", required=True, type=Path, help="VeOmni run directory")
    parser.add_argument("--step", required=True, type=int, help="Expected global step")
    parser.add_argument(
        "--result-json",
        type=Path,
        help="Write an atomic machine-readable success record to this path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.step <= 0:
        raise SystemExit("--step must be a positive integer")

    run = args.run.expanduser().resolve()
    dcp = run / "checkpoints" / f"global_step_{args.step}"
    hf = dcp / "hf_ckpt"
    metadata = dcp / ".metadata"
    hf_index = hf / "model.safetensors.index.json"
    hf_single = hf / "model.safetensors"
    hf_config = hf / "config.json"

    if not metadata.is_file() or metadata.stat().st_size == 0:
        raise SystemExit(f"DCP metadata missing or empty: {metadata}")
    if not hf.is_dir():
        raise SystemExit(f"HF checkpoint directory missing: {hf}")
    if not hf_index.is_file() and not hf_single.is_file():
        raise SystemExit(f"HF safetensors weights missing: {hf}")
    if not hf_config.is_file() or hf_config.stat().st_size == 0:
        raise SystemExit(f"HF config missing or empty: {hf_config}")

    print(f"Bit-exact verification starting: step={args.step}", flush=True)
    print(f"  DCP: {dcp}", flush=True)
    print(f"  HF:  {hf}", flush=True)
    verified = verify_dcp_to_hf_conversion(str(dcp), str(hf))
    if not verified:
        raise SystemExit(f"Bit-exact DCP/HF verification failed at step {args.step}")

    weight_manifest = hf_index if hf_index.is_file() else hf_single
    weight_paths = hf_weight_paths(hf)
    dcp_storage_paths = sorted(dcp.rglob("*.distcp"))
    if not dcp_storage_paths:
        raise SystemExit(f"No DCP storage shards found: {dcp}")
    result = {
        "verified": True,
        "comparison": "all model tensors, BF16, rtol=0, atol=0",
        "global_step": args.step,
        "run": str(run),
        "dcp": str(dcp),
        "hf": str(hf),
        "dcp_metadata_sha256": sha256_file(metadata),
        "dcp_storage_files": [
            {
                **file_fingerprint(path, include_sha256=True),
                "path": str(path.relative_to(dcp)),
            }
            for path in dcp_storage_paths
        ],
        "hf_config_sha256": sha256_file(hf_config),
        "hf_weight_manifest": weight_manifest.name,
        "hf_weight_manifest_sha256": sha256_file(weight_manifest),
        "hf_weight_files": [
            file_fingerprint(path, include_sha256=True) for path in weight_paths
        ],
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.result_json is not None:
        atomic_write_json(args.result_json.expanduser().resolve(), result)
        print(f"Success record: {args.result_json.expanduser().resolve()}", flush=True)
    print(f"Bit-exact verification passed: step={args.step}", flush=True)


if __name__ == "__main__":
    main()
