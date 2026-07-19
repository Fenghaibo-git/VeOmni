import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from projects.compiled_sft.indexed_pickle import IndexedPickleDataset
from projects.compiled_sft.sample_compiled_dataset import SamplingError, sample_compiled_dataset


def _record(length, supervised_positions):
    mask = np.zeros(length, dtype=np.float16)
    mask[supervised_positions] = 1
    return {
        "tokens": np.arange(length, dtype=np.int32),
        "loss_mask": mask,
    }


def _write_round_robin_source(root, records, num_shards=2):
    shards = []
    for shard_id in range(num_shards):
        shard_records = records[shard_id::num_shards]
        shard_dir = root / f"shard-{shard_id:05d}"
        shard_dir.mkdir()
        offsets = []
        sizes = []
        payload = bytearray()
        for record in shard_records:
            encoded = pickle.dumps(record, protocol=4)
            offsets.append(len(payload))
            sizes.append(len(encoded))
            payload.extend(encoded)
        (shard_dir / "data.bin").write_bytes(payload)
        np.savez(
            shard_dir / "index.npz",
            offsets=np.asarray(offsets, dtype=np.uint64),
            sizes=np.asarray(sizes, dtype=np.uint64),
        )
        (shard_dir / ".success").write_text("")
        shards.append({"path": shard_dir.name, "size": len(shard_records)})
    manifest = {
        "length": len(records),
        "shards": shards,
        "sample_meta": [len(record["tokens"]) for record in records],
    }
    with (root / "compiled_dataset.pkl").open("wb") as handle:
        pickle.dump(manifest, handle, protocol=4)


class SampleCompiledDatasetTest(unittest.TestCase):
    def test_length_filter_uniform_sample_and_supervision_rejection(self):
        records = [
            _record(3, [1]),
            _record(6, [5]),  # rejected by max length
            _record(4, [2]),
            _record(2, [0]),  # labels[0] is masked, so this has no usable supervision
            _record(4, [3]),
            _record(3, [1, 2]),
            _record(3, [2]),  # uneven final round: shard 0 has one extra record
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            _write_round_robin_source(source, records)

            report = sample_compiled_dataset(
                source,
                output,
                max_seq_len=4,
                sample_size=3,
                seed=42,
                progress_every=0,
            )

            selected_ids = np.load(output / "selected_global_ids.npy").tolist()
            candidates = np.asarray([0, 2, 3, 4, 5, 6], dtype=np.int64)
            expected_order = np.random.Generator(np.random.PCG64(42)).permutation(candidates)
            expected_ids = [int(index) for index in expected_order if index != 3][:3]
            self.assertEqual(selected_ids, expected_ids)
            self.assertEqual(report["filter_and_sample"]["length_rejected_count"], 1)
            self.assertEqual(report["filter_and_sample"]["selected_count"], 3)
            self.assertTrue((output / ".success").is_file())

            sampled = IndexedPickleDataset(str(output))
            self.assertEqual(len(sampled), 3)
            for output_index, source_id in enumerate(expected_ids):
                decoded = sampled[output_index]
                self.assertTrue(np.array_equal(decoded["tokens"], records[source_id]["tokens"]))
                self.assertTrue(np.array_equal(decoded["loss_mask"], records[source_id]["loss_mask"]))
            sampled.close()

    def test_refuses_to_overwrite_output(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            output.mkdir()
            _write_round_robin_source(source, [_record(3, [1])], num_shards=1)
            with self.assertRaisesRegex(SamplingError, "refusing to overwrite"):
                sample_compiled_dataset(
                    source,
                    output,
                    max_seq_len=4,
                    sample_size=1,
                    seed=42,
                    progress_every=0,
                )


if __name__ == "__main__":
    unittest.main()
