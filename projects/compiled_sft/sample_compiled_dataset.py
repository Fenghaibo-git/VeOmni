"""Create an auditable uniform sample from a sharded compiled SFT dataset.

The Step-3.5 compiled dataset stores logical records round-robin across shards:

``shard_id = global_id % num_shards`` and
``local_id = global_id // num_shards``.

``compiled_dataset.pkl`` contains the token length for each logical global ID.
This script first applies a deterministic raw-length filter, then uniformly
shuffles the eligible global IDs with a fixed NumPy seed and accepts the first
``sample_size`` records with at least one causal-LM supervision token.  It does
not perform quality weighting, length weighting, domain balancing, or dedup.

Selected pickle payloads are copied byte-for-byte into a regular
``data.bin``/``index.npz`` pair understood by :class:`IndexedPickleDataset`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np


ALGORITHM_NAME = "length_filter_then_numpy_uniform_v1"
SAMPLING_UNIT = "compiled_record"


class SamplingError(RuntimeError):
    """Raised when the source dataset or requested sample is invalid."""


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(source_dir: Path) -> dict[str, Any]:
    manifest_path = source_dir / "compiled_dataset.pkl"
    if not manifest_path.is_file():
        raise SamplingError(f"Missing compiled dataset manifest: {manifest_path}")
    try:
        with manifest_path.open("rb") as handle:
            manifest = pickle.load(handle)
    except Exception as exc:
        raise SamplingError(f"Cannot load {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise SamplingError(f"Manifest must be a dict, got {type(manifest).__name__}")
    missing = {"length", "shards", "sample_meta"}.difference(manifest)
    if missing:
        raise SamplingError(f"Manifest is missing fields: {sorted(missing)}")
    return manifest


def _validate_manifest(
    manifest: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], np.ndarray]:
    try:
        source_count = int(manifest["length"])
    except (TypeError, ValueError) as exc:
        raise SamplingError(f"Manifest length is not an integer: {manifest['length']!r}") from exc
    if source_count <= 0:
        raise SamplingError(f"Manifest length must be positive, got {source_count}")

    shards = manifest["shards"]
    if not isinstance(shards, list) or not shards:
        raise SamplingError("Manifest shards must be a non-empty list")

    canonical_paths = [f"shard-{shard_id:05d}" for shard_id in range(len(shards))]
    actual_paths: list[str] = []
    declared_sizes: list[int] = []
    for shard_id, shard in enumerate(shards):
        if not isinstance(shard, dict) or {"path", "size"}.difference(shard):
            raise SamplingError(f"Malformed shard entry {shard_id}: {shard!r}")
        actual_paths.append(str(shard["path"]))
        try:
            declared_size = int(shard["size"])
        except (TypeError, ValueError) as exc:
            raise SamplingError(f"Shard {shard_id} has invalid size: {shard['size']!r}") from exc
        if declared_size <= 0:
            raise SamplingError(f"Shard {shard_id} has non-positive size {declared_size}")
        declared_sizes.append(declared_size)

    if actual_paths != canonical_paths:
        raise SamplingError(
            "Shard order is not canonical; expected "
            f"{canonical_paths[:3]}... but found {actual_paths[:3]}..."
        )
    if sum(declared_sizes) != source_count:
        raise SamplingError(
            f"Shard sizes sum to {sum(declared_sizes)}, manifest length is {source_count}"
        )

    # The compiler distributes logical global IDs round-robin over shards.
    num_shards = len(shards)
    expected_sizes = [
        ((source_count - 1 - shard_id) // num_shards + 1) if shard_id < source_count else 0
        for shard_id in range(num_shards)
    ]
    if declared_sizes != expected_sizes:
        raise SamplingError(
            "Shard sizes do not match the required round-robin global-ID layout: "
            f"expected {expected_sizes[:8]}..., found {declared_sizes[:8]}..."
        )

    sample_meta = np.asarray(manifest["sample_meta"])
    if sample_meta.ndim != 1 or len(sample_meta) != source_count:
        raise SamplingError(
            f"sample_meta must be one-dimensional with {source_count} entries, "
            f"got shape {sample_meta.shape}"
        )
    if not np.issubdtype(sample_meta.dtype, np.integer):
        raise SamplingError(f"sample_meta must contain integer token lengths, got {sample_meta.dtype}")
    sample_lengths = sample_meta.astype(np.int64, copy=False)
    if np.any(sample_lengths <= 0):
        bad_id = int(np.flatnonzero(sample_lengths <= 0)[0])
        raise SamplingError(
            f"sample_meta contains non-positive length {int(sample_lengths[bad_id])} at global ID {bad_id}"
        )
    return source_count, shards, sample_lengths


def _load_and_validate_indices(
    source_dir: Path,
    shards: Sequence[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray], list[dict[str, Any]], str]:
    all_offsets: list[np.ndarray] = []
    all_sizes: list[np.ndarray] = []
    index_provenance: list[dict[str, Any]] = []
    combined_digest = hashlib.sha256()

    for shard_id, shard in enumerate(shards):
        shard_dir = source_dir / str(shard["path"])
        data_path = shard_dir / "data.bin"
        index_path = shard_dir / "index.npz"
        success_path = shard_dir / ".success"
        for required_path in (data_path, index_path, success_path):
            if not required_path.exists():
                raise SamplingError(f"Missing required shard file: {required_path}")

        try:
            with np.load(index_path, allow_pickle=False) as index:
                missing = {"offsets", "sizes"}.difference(index.files)
                if missing:
                    raise SamplingError(f"{index_path} is missing arrays: {sorted(missing)}")
                offsets = np.asarray(index["offsets"])
                sizes = np.asarray(index["sizes"])
        except SamplingError:
            raise
        except Exception as exc:
            raise SamplingError(f"Cannot read {index_path}: {exc}") from exc

        declared_size = int(shard["size"])
        if offsets.ndim != 1 or sizes.ndim != 1 or len(offsets) != len(sizes):
            raise SamplingError(f"Malformed offsets/sizes arrays in {index_path}")
        if len(offsets) != declared_size:
            raise SamplingError(
                f"{index_path} has {len(offsets)} records, manifest declares {declared_size}"
            )
        if not np.issubdtype(offsets.dtype, np.integer) or not np.issubdtype(sizes.dtype, np.integer):
            raise SamplingError(f"Non-integer offsets/sizes in {index_path}")

        offsets = offsets.astype(np.uint64, copy=True)
        sizes = sizes.astype(np.uint64, copy=True)
        if int(offsets[0]) != 0 or np.any(sizes == 0):
            raise SamplingError(f"Invalid first offset or non-positive record size in {index_path}")
        if len(offsets) > 1 and np.any(offsets[1:] != offsets[:-1] + sizes[:-1]):
            bad_local = int(np.flatnonzero(offsets[1:] != offsets[:-1] + sizes[:-1])[0]) + 1
            raise SamplingError(f"Non-contiguous index {index_path} at local record {bad_local}")
        indexed_bytes = int(offsets[-1]) + int(sizes[-1])
        data_bytes = data_path.stat().st_size
        if indexed_bytes != data_bytes:
            raise SamplingError(
                f"{index_path} covers {indexed_bytes} bytes, but {data_path} has {data_bytes}"
            )

        index_sha256 = _sha256_file(index_path)
        combined_digest.update(str(shard["path"]).encode("utf-8"))
        combined_digest.update(bytes.fromhex(index_sha256))
        index_provenance.append(
            {
                "shard_id": shard_id,
                "path": str(shard["path"]),
                "records": declared_size,
                "data_bytes": data_bytes,
                "index_bytes": index_path.stat().st_size,
                "index_sha256": index_sha256,
            }
        )
        all_offsets.append(offsets)
        all_sizes.append(sizes)

    return all_offsets, all_sizes, index_provenance, combined_digest.hexdigest()


def _validate_record(
    record: Any,
    *,
    global_id: int,
    expected_length: int,
    max_seq_len: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    if not isinstance(record, dict):
        raise SamplingError(f"Global ID {global_id}: record is {type(record).__name__}, not dict")
    missing = {"tokens", "loss_mask"}.difference(record)
    if missing:
        raise SamplingError(f"Global ID {global_id}: missing fields {sorted(missing)}")
    tokens = record["tokens"]
    loss_mask = record["loss_mask"]
    if not isinstance(tokens, np.ndarray) or tokens.dtype != np.dtype(np.int32) or tokens.ndim != 1:
        raise SamplingError(
            f"Global ID {global_id}: tokens must be 1-D int32 ndarray, got "
            f"{type(tokens).__name__}/{getattr(tokens, 'dtype', None)}/{getattr(tokens, 'shape', None)}"
        )
    if (
        not isinstance(loss_mask, np.ndarray)
        or loss_mask.dtype != np.dtype(np.float16)
        or loss_mask.ndim != 1
    ):
        raise SamplingError(
            f"Global ID {global_id}: loss_mask must be 1-D float16 ndarray, got "
            f"{type(loss_mask).__name__}/{getattr(loss_mask, 'dtype', None)}/{getattr(loss_mask, 'shape', None)}"
        )
    if len(tokens) != len(loss_mask) or len(tokens) == 0:
        raise SamplingError(
            f"Global ID {global_id}: invalid tokens/loss_mask lengths {len(tokens)}/{len(loss_mask)}"
        )
    if len(tokens) != expected_length:
        raise SamplingError(
            f"Global ID {global_id}: manifest length {expected_length}, decoded length {len(tokens)}; "
            "the round-robin shard mapping or manifest is inconsistent"
        )
    if len(tokens) > max_seq_len:
        raise SamplingError(
            f"Global ID {global_id}: decoded length {len(tokens)} passed a <= {max_seq_len} filter"
        )
    if not np.all(np.isfinite(loss_mask)):
        raise SamplingError(f"Global ID {global_id}: loss_mask contains non-finite values")
    # The loader always masks labels[0]. Causal cross entropy then predicts
    # labels[1:], so only positive mask values from position 1 onward count.
    supervised_tokens = int(np.count_nonzero(loss_mask[1:] > 0))
    return tokens, loss_mask, supervised_tokens


def _describe(values: Sequence[int]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.int64)
    if array.size == 0:
        return {"count": 0}
    quantiles = np.quantile(array, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "count": int(array.size),
        "sum": int(array.sum()),
        "min": int(array.min()),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p01": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "p50": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "p99": float(quantiles[6]),
        "max": int(array.max()),
    }


def sample_compiled_dataset(
    source_dir: Path,
    output_dir: Path,
    *,
    max_seq_len: int,
    sample_size: int,
    seed: int,
    progress_every: int = 2_000,
) -> dict[str, Any]:
    """Filter, uniformly sample, validate, and materialize a compiled dataset."""

    source_dir = source_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if max_seq_len <= 1:
        raise SamplingError(f"max_seq_len must be greater than one, got {max_seq_len}")
    if sample_size <= 0:
        raise SamplingError(f"sample_size must be positive, got {sample_size}")
    if output_dir.exists():
        raise SamplingError(f"Output already exists; refusing to overwrite: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest(source_dir)
    source_count, shards, sample_lengths = _validate_manifest(manifest)
    offsets, sizes, index_provenance, source_index_set_sha256 = _load_and_validate_indices(
        source_dir, shards
    )

    length_eligible_ids = np.flatnonzero(sample_lengths <= max_seq_len).astype(np.int64, copy=False)
    if sample_size > len(length_eligible_ids):
        raise SamplingError(
            f"Requested {sample_size} records, but only {len(length_eligible_ids)} pass length <= {max_seq_len}"
        )

    # This intentionally mirrors ``Dataset.shuffle(seed).select(range(K))``:
    # one global, record-level, uniform permutation without replacement.
    rng = np.random.Generator(np.random.PCG64(seed))
    shuffled_candidates = rng.permutation(length_eligible_ids)

    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.incomplete-", dir=output_dir.parent))
    source_handles: list[BinaryIO | None] = [None] * len(shards)
    selected_global_ids: list[int] = []
    selected_lengths: list[int] = []
    selected_supervised: list[int] = []
    selected_payload_hashes: list[str] = []
    output_offsets: list[int] = []
    output_sizes: list[int] = []
    no_supervision_rejections = 0
    candidates_examined = 0
    output_digest = hashlib.sha256()

    try:
        csv_path = temp_dir / "selected_records.csv"
        with (temp_dir / "data.bin").open("wb") as output_handle, csv_path.open(
            "w", newline="", encoding="utf-8"
        ) as csv_handle:
            writer = csv.DictWriter(
                csv_handle,
                fieldnames=[
                    "output_index",
                    "global_id",
                    "source_shard",
                    "source_local_id",
                    "source_offset",
                    "record_size",
                    "raw_length",
                    "supervised_tokens",
                    "payload_sha256",
                ],
            )
            writer.writeheader()

            num_shards = len(shards)
            for candidate in shuffled_candidates:
                global_id = int(candidate)
                candidates_examined += 1
                shard_id = global_id % num_shards
                local_id = global_id // num_shards
                if local_id >= int(shards[shard_id]["size"]):
                    raise SamplingError(
                        f"Global ID {global_id} maps outside shard {shard_id} at local ID {local_id}"
                    )

                if source_handles[shard_id] is None:
                    source_handles[shard_id] = (
                        source_dir / str(shards[shard_id]["path"]) / "data.bin"
                    ).open("rb")
                source_handle = source_handles[shard_id]
                assert source_handle is not None
                source_offset = int(offsets[shard_id][local_id])
                record_size = int(sizes[shard_id][local_id])
                source_handle.seek(source_offset)
                payload = source_handle.read(record_size)
                if len(payload) != record_size:
                    raise SamplingError(
                        f"Short read for global ID {global_id}: wanted {record_size}, got {len(payload)}"
                    )
                try:
                    record = pickle.loads(payload)
                except Exception as exc:
                    raise SamplingError(f"Cannot decode global ID {global_id}: {exc}") from exc

                _, _, supervised_tokens = _validate_record(
                    record,
                    global_id=global_id,
                    expected_length=int(sample_lengths[global_id]),
                    max_seq_len=max_seq_len,
                )
                if supervised_tokens == 0:
                    no_supervision_rejections += 1
                    continue

                output_index = len(selected_global_ids)
                output_offset = output_handle.tell()
                output_handle.write(payload)
                output_digest.update(payload)
                payload_sha256 = hashlib.sha256(payload).hexdigest()

                selected_global_ids.append(global_id)
                selected_lengths.append(int(sample_lengths[global_id]))
                selected_supervised.append(supervised_tokens)
                selected_payload_hashes.append(payload_sha256)
                output_offsets.append(output_offset)
                output_sizes.append(record_size)
                writer.writerow(
                    {
                        "output_index": output_index,
                        "global_id": global_id,
                        "source_shard": str(shards[shard_id]["path"]),
                        "source_local_id": local_id,
                        "source_offset": source_offset,
                        "record_size": record_size,
                        "raw_length": int(sample_lengths[global_id]),
                        "supervised_tokens": supervised_tokens,
                        "payload_sha256": payload_sha256,
                    }
                )

                if progress_every > 0 and len(selected_global_ids) % progress_every == 0:
                    print(
                        f"selected {len(selected_global_ids):,}/{sample_size:,} "
                        f"(examined {candidates_examined:,})",
                        flush=True,
                    )
                if len(selected_global_ids) == sample_size:
                    break

        if len(selected_global_ids) != sample_size:
            raise SamplingError(
                f"Only {len(selected_global_ids)} valid supervised records found after examining "
                f"{candidates_examined} length-eligible candidates"
            )

        np.savez(
            temp_dir / "index.npz",
            offsets=np.asarray(output_offsets, dtype=np.uint64),
            sizes=np.asarray(output_sizes, dtype=np.uint64),
        )
        np.save(temp_dir / "selected_global_ids.npy", np.asarray(selected_global_ids, dtype=np.int64))

        hash_counts = Counter(selected_payload_hashes)
        duplicate_groups = sum(count > 1 for count in hash_counts.values())
        duplicate_excess = sum(count - 1 for count in hash_counts.values() if count > 1)
        shard_counts = Counter(global_id % len(shards) for global_id in selected_global_ids)
        selected_ids_sha256 = hashlib.sha256(
            np.asarray(selected_global_ids, dtype="<i8").tobytes()
        ).hexdigest()
        report: dict[str, Any] = {
            "algorithm": {
                "name": ALGORITHM_NAME,
                "sampling_unit": SAMPLING_UNIT,
                "stepfun_sampling_logic": False,
                "length_filter": f"raw token length <= {max_seq_len}",
                "supervision_filter": "loss_mask[1:] contains at least one value > 0",
                "uniform_without_replacement": True,
                "rng": "numpy.random.Generator(numpy.random.PCG64(seed)).permutation",
                "seed": seed,
                "quality_weighting": False,
                "length_weighting": False,
                "domain_rebalancing": False,
                "deduplication": False,
                "output_order": "uniform permutation order",
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": " ".join(sys.argv),
            "versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
            },
            "source": {
                "directory": str(source_dir),
                "manifest_sha256": _sha256_file(source_dir / "compiled_dataset.pkl"),
                "index_set_sha256": source_index_set_sha256,
                "record_count": source_count,
                "shard_count": len(shards),
                "shards": index_provenance,
            },
            "filter_and_sample": {
                "max_seq_len": max_seq_len,
                "requested_sample_size": sample_size,
                "length_eligible_count": int(len(length_eligible_ids)),
                "length_rejected_count": int(source_count - len(length_eligible_ids)),
                "candidates_examined": candidates_examined,
                "no_supervision_rejected_while_sampling": no_supervision_rejections,
                "selected_count": len(selected_global_ids),
                "raw_length": _describe(selected_lengths),
                "supervised_tokens": _describe(selected_supervised),
                "per_shard_selected_count": {
                    str(shards[shard_id]["path"]): shard_counts.get(shard_id, 0)
                    for shard_id in range(len(shards))
                },
            },
            "duplicates": {
                "policy": "kept; records are sampled as independent source occurrences",
                "selected_unique_payloads": len(hash_counts),
                "selected_duplicate_groups": duplicate_groups,
                "selected_duplicate_excess_records": duplicate_excess,
                "selected_max_multiplicity": max(hash_counts.values()),
            },
            "output": {
                "directory": str(output_dir),
                "data_bytes": int(sum(output_sizes)),
                "data_sha256": output_digest.hexdigest(),
                "index_sha256": _sha256_file(temp_dir / "index.npz"),
                "selected_global_ids_sha256": selected_ids_sha256,
                "selected_records_csv_sha256": _sha256_file(csv_path),
            },
        }
        (temp_dir / "sample_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (temp_dir / ".success").write_text("", encoding="utf-8")
        os.replace(temp_dir, output_dir)
        return report
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        for handle in source_handles:
            if handle is not None:
                handle.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=16_384)
    parser.add_argument("--sample-size", type=int, default=20_661)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=2_000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report = sample_compiled_dataset(
            args.source_dir,
            args.output_dir,
            max_seq_len=args.max_seq_len,
            sample_size=args.sample_size,
            seed=args.seed,
            progress_every=args.progress_every,
        )
    except SamplingError as exc:
        print(f"sampling failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report["filter_and_sample"], indent=2, sort_keys=True))
    print(f"sample written to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
