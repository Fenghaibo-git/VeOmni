import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from projects.compiled_sft.indexed_pickle import (
    IndexedPickleDataset,
    IndexedPickleValidationError,
    process_compiled_sft_example,
)
from veomni.utils.constants import IGNORE_INDEX


def _write_dataset(tmp_path, records):
    offsets = []
    sizes = []
    payload = bytearray()
    for record in records:
        encoded = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
        offsets.append(len(payload))
        sizes.append(len(encoded))
        payload.extend(encoded)
    data_path = tmp_path / "data.bin"
    data_path.write_bytes(payload)
    np.savez(
        tmp_path / "index.npz",
        offsets=np.asarray(offsets, dtype=np.uint64),
        sizes=np.asarray(sizes, dtype=np.uint64),
    )
    return data_path


def _record(tokens, loss_mask):
    return {
        "tokens": np.asarray(tokens, dtype=np.int32),
        "loss_mask": np.asarray(loss_mask, dtype=np.float16),
    }


class IndexedPickleDatasetTest(unittest.TestCase):
    def test_read_tail_truncation_and_loss_mask(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_path = _write_dataset(
                Path(tmp_dir),
                [_record([10, 11, 12, 13, 14, 15], [0, 1, 1, 0, 1, 0])],
            )
            dataset = IndexedPickleDataset(str(data_path))

            raw = dataset[0]
            self.assertEqual(raw["tokens"].dtype, np.dtype(np.int32))
            self.assertEqual(raw["loss_mask"].dtype, np.dtype(np.float16))

            transformed = process_compiled_sft_example(raw, max_seq_len=4)[0]
            self.assertTrue(torch.equal(transformed["input_ids"], torch.tensor([12, 13, 14, 15])))
            self.assertTrue(torch.equal(transformed["attention_mask"], torch.ones(4, dtype=torch.long)))
            self.assertTrue(
                torch.equal(
                    transformed["labels"],
                    torch.tensor([IGNORE_INDEX, IGNORE_INDEX, 14, IGNORE_INDEX]),
                )
            )
            self.assertTrue(all(value.dtype == torch.long for value in transformed.values()))
            dataset.close()

    def test_rejects_non_contiguous_index(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            data_path = _write_dataset(tmp_path, [_record([1], [1]), _record([2], [1])])
            with np.load(tmp_path / "index.npz") as index:
                offsets = index["offsets"].copy()
                sizes = index["sizes"].copy()
            offsets[1] += 1
            np.savez(tmp_path / "index.npz", offsets=offsets, sizes=sizes)

            with self.assertRaisesRegex(IndexedPickleValidationError, "not contiguous"):
                IndexedPickleDataset(str(data_path))

    def test_rejects_incomplete_data_file_with_copy_hint(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            data_path = _write_dataset(tmp_path, [_record([1, 2, 3], [0, 1, 1])])
            data_path.write_bytes(data_path.read_bytes()[:-1])

            with self.assertRaisesRegex(IndexedPickleValidationError, "incomplete.*still be being copied"):
                IndexedPickleDataset(str(data_path))

    def test_rejects_nonfinite_and_nonbinary_loss_masks(self):
        for bad_value, message in [(np.nan, "NaN or infinity"), (0.5, "only 0/1")]:
            with self.subTest(bad_value=bad_value), tempfile.TemporaryDirectory() as tmp_dir:
                data_path = _write_dataset(Path(tmp_dir), [_record([1, 2], [0, bad_value])])
                dataset = IndexedPickleDataset(str(data_path))
                with self.assertRaisesRegex(IndexedPickleValidationError, message):
                    dataset[0]
                dataset.close()

    def test_rejects_record_without_usable_supervision(self):
        record = _record([10, 11, 12], [0, 0, 0])
        with self.assertRaisesRegex(IndexedPickleValidationError, "no usable causal-LM supervision"):
            process_compiled_sft_example(record, max_seq_len=3)

    def test_rejects_token_outside_bound_tokenizer(self):
        record = _record([0, 4], [0, 1])

        class _Tokenizer:
            def __len__(self):
                return 4

        with self.assertRaisesRegex(IndexedPickleValidationError, "outside tokenizer size"):
            process_compiled_sft_example(record, max_seq_len=3, tokenizer=_Tokenizer())


if __name__ == "__main__":
    unittest.main()
