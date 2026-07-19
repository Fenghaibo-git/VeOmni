import unittest

import torch

from projects.reanchor_qwen3.reanchor_qwen3.collator import ReAnchorCollator
from projects.reanchor_qwen3.reanchor_qwen3.losses import (
    autoregressive_next_token_loss,
    same_position_denoising_loss,
)


class CollatorLossTest(unittest.TestCase):
    def test_bd_collator_masks_only_eligible_labels(self):
        collator = ReAnchorCollator(
            mode="bd",
            max_seq_len=8,
            pad_token_id=0,
            mask_token_id=99,
            noise_prob_low=1.0,
            noise_prob_high=1.0,
            block_size=2,
        )
        batch = collator(
            [
                {
                    "input_ids": torch.tensor([10, 11, 12, 13]),
                    "attention_mask": torch.tensor([1, 1, 1, 1]),
                    "labels": torch.tensor([-100, 11, -100, 13]),
                }
            ]
        )
        self.assertEqual(batch["noisy_input_ids"].tolist(), [[10, 99, 12, 99]])
        self.assertEqual(batch["clean_input_ids"].tolist(), [[10, 11, 12, 13]])
        self.assertEqual(batch["input_ids"].tolist(), [[10, 99, 12, 99, 10, 11, 12, 13]])
        self.assertEqual(batch["position_ids"].tolist(), [[0, 1, 2, 3, 0, 1, 2, 3]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 11, -100, 13]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1]])
        self.assertIn("full_attention", batch["qwen_attention_mask"])
        self.assertEqual(tuple(batch["qwen_attention_mask"]["full_attention"].shape), (1, 1, 8, 8))
        self.assertEqual(batch["target_mask"].tolist(), [[False, True, False, True]])

    def test_ar_collator_sets_first_label_ignore(self):
        collator = ReAnchorCollator(mode="ar", max_seq_len=8, pad_token_id=0, block_size=2)
        batch = collator(
            [
                {
                    "input_ids": torch.tensor([10, 11, 12]),
                    "attention_mask": torch.tensor([1, 1, 1]),
                    "labels": torch.tensor([10, 11, 12]),
                }
            ]
        )
        self.assertEqual(batch["labels"].tolist(), [[-100, 11, 12]])

    def test_padding_does_not_create_targets(self):
        collator = ReAnchorCollator(
            mode="bd",
            max_seq_len=8,
            pad_token_id=0,
            mask_token_id=99,
            noise_prob_low=1.0,
            noise_prob_high=1.0,
            block_size=2,
        )
        batch = collator(
            [
                {
                    "input_ids": torch.tensor([10, 11, 12]),
                    "attention_mask": torch.tensor([1, 1, 1]),
                    "labels": torch.tensor([10, 11, 12]),
                },
                {
                    "input_ids": torch.tensor([20]),
                    "attention_mask": torch.tensor([1]),
                    "labels": torch.tensor([20]),
                },
            ]
        )
        self.assertEqual(batch["labels"][1].tolist(), [-100, -100, -100])
        self.assertEqual(batch["noisy_input_ids"][1].tolist(), [20, 0, 0])
        self.assertEqual(batch["clean_input_ids"][1].tolist(), [20, 0, 0])
        self.assertEqual(batch["input_ids"][1].tolist(), [20, 0, 0, 20, 0, 0])

    def test_anchor_token_is_not_noised_even_when_labeled(self):
        collator = ReAnchorCollator(
            mode="bd",
            max_seq_len=8,
            pad_token_id=0,
            mask_token_id=99,
            noise_prob_low=1.0,
            noise_prob_high=1.0,
            block_size=2,
        )
        batch = collator(
            [
                {
                    "input_ids": torch.tensor([10, 11, 12]),
                    "attention_mask": torch.tensor([1, 1, 1]),
                    "labels": torch.tensor([10, 11, 12]),
                }
            ]
        )
        self.assertEqual(batch["target_mask"].tolist(), [[False, True, True]])
        self.assertEqual(batch["noisy_input_ids"].tolist(), [[10, 99, 99]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 11, 12]])

    def test_same_position_loss_uses_current_token_label(self):
        logits = torch.zeros(1, 2, 5)
        logits[0, 0, 3] = 8.0
        logits[0, 1, 4] = 8.0
        labels = torch.tensor([[3, -100]])
        good_loss = same_position_denoising_loss(logits, labels)
        bad_loss = same_position_denoising_loss(logits, torch.tensor([[4, -100]]))
        self.assertLess(good_loss.item(), bad_loss.item())

    def test_ar_loss_uses_next_token_label(self):
        logits = torch.zeros(1, 3, 5)
        logits[0, 0, 2] = 8.0
        logits[0, 1, 3] = 8.0
        labels = torch.tensor([[-100, 2, 3]])
        good_loss = autoregressive_next_token_loss(logits, labels)
        bad_loss = autoregressive_next_token_loss(logits, torch.tensor([[-100, 4, 4]]))
        self.assertLess(good_loss.item(), bad_loss.item())

    def test_bd_reanchor_batches_only_differ_by_attention_mask(self):
        features = [
            {
                "input_ids": torch.tensor([10, 11, 12, 13, 14]),
                "attention_mask": torch.tensor([1, 1, 1, 1, 1]),
                "labels": torch.tensor([-100, 11, 12, 13, 14]),
            }
        ]
        kwargs = dict(
            max_seq_len=8,
            pad_token_id=0,
            mask_token_id=99,
            noise_prob_low=0.5,
            noise_prob_high=0.5,
            block_size=2,
            seed=123,
        )
        bd = ReAnchorCollator(mode="bd", **kwargs)(features)
        reanchor = ReAnchorCollator(mode="reanchor", **kwargs)(features)

        for key in [
            "input_ids",
            "attention_mask",
            "position_ids",
            "labels",
            "clean_input_ids",
            "noisy_input_ids",
            "target_mask",
            "block_ids",
        ]:
            self.assertTrue(torch.equal(bd[key], reanchor[key]), key)

        bd_visible = bd["qwen_attention_mask"]["full_attention"].eq(0)
        reanchor_visible = reanchor["qwen_attention_mask"]["full_attention"].eq(0)
        source_len = bd["labels"].size(1)
        non_anchor_rows = torch.ones(source_len * 2, dtype=torch.bool)
        non_anchor_rows[0] = False
        non_anchor_rows[source_len] = False
        self.assertFalse(torch.equal(bd_visible, reanchor_visible))
        self.assertTrue(torch.equal(bd_visible[:, :, non_anchor_rows, :], reanchor_visible[:, :, non_anchor_rows, :]))
        self.assertTrue(torch.equal(bd_visible[:, :, non_anchor_rows, 0], reanchor_visible[:, :, non_anchor_rows, 0]))
        self.assertTrue(torch.equal(bd_visible[:, :, non_anchor_rows, source_len], reanchor_visible[:, :, non_anchor_rows, source_len]))

    def test_deterministic_noising_is_independent_of_collator_call_order(self):
        features = [
            {
                "input_ids": torch.tensor([10, 11, 12, 13, 14, 15]),
                "attention_mask": torch.tensor([1, 1, 1, 1, 1, 1]),
                "labels": torch.tensor([10, 11, 12, 13, 14, 15]),
            }
        ]
        first = ReAnchorCollator(
            mode="bd", max_seq_len=8, pad_token_id=0, mask_token_id=99, block_size=2, seed=7
        )
        second = ReAnchorCollator(
            mode="bd", max_seq_len=8, pad_token_id=0, mask_token_id=99, block_size=2, seed=7
        )
        _ = first(features)
        batch_a = first(features)
        batch_b = second(features)
        self.assertTrue(torch.equal(batch_a["input_ids"], batch_b["input_ids"]))
        self.assertTrue(torch.equal(batch_a["target_mask"], batch_b["target_mask"]))
        self.assertTrue(
            (batch_a["noisy_input_ids"][batch_a["target_mask"]] != batch_a["labels"][batch_a["target_mask"]]).all()
        )


if __name__ == "__main__":
    unittest.main()
