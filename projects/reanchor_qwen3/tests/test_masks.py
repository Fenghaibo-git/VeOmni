import unittest

import torch

from projects.reanchor_qwen3.reanchor_qwen3.masks import (
    anchor_rows,
    block_diffusion_visibility,
    build_visibility_mask,
    causal_visibility,
    concat_block_diffusion_visibility,
    concat_reanchor_visibility,
    reanchor_visibility,
    visibility_to_additive_mask,
)


class MaskTest(unittest.TestCase):
    def test_ar_mask_is_causal(self):
        visible = causal_visibility(torch.ones(1, 5, dtype=torch.long))[0]
        expected = torch.tensor(
            [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(visible, expected))

    def test_bd_sees_previous_blocks_and_current_block(self):
        visible = block_diffusion_visibility(torch.ones(1, 6, dtype=torch.long), block_size=2)[0]
        expected = torch.tensor(
            [
                [1, 1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(visible, expected))

    def test_concat_bd_uses_noisy_and_clean_views(self):
        visible = concat_block_diffusion_visibility(torch.ones(1, 8, dtype=torch.long), block_size=4)[0]
        # N0 sees only current noisy block N0..N3.
        self.assertEqual(visible[0].tolist(), [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        # N5 sees current noisy block N4..N7 plus previous clean block C0..C3.
        self.assertEqual(visible[5].tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
        # C0 sees clean block C0..C3 and never noisy keys.
        self.assertEqual(visible[8].tolist(), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
        # C5 sees clean blocks C0..C7 and never noisy keys.
        self.assertEqual(visible[13].tolist(), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])

    def test_concat_reanchor_only_changes_duplicate_anchor_rows(self):
        attention = torch.ones(1, 8, dtype=torch.long)
        bd = concat_block_diffusion_visibility(attention, block_size=4)
        reanchor = concat_reanchor_visibility(attention, block_size=4)
        self.assertEqual(reanchor[0, 0].tolist(), [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(reanchor[0, 8].tolist(), [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        non_anchor_rows = torch.ones(16, dtype=torch.bool)
        non_anchor_rows[0] = False
        non_anchor_rows[8] = False
        self.assertTrue(torch.equal(bd[:, non_anchor_rows, :], reanchor[:, non_anchor_rows, :]))
        self.assertTrue(torch.equal(bd[:, non_anchor_rows, 0], reanchor[:, non_anchor_rows, 0]))
        self.assertTrue(torch.equal(bd[:, non_anchor_rows, 8], reanchor[:, non_anchor_rows, 8]))

    def test_reanchor_anchor_rows_self_only(self):
        visible = reanchor_visibility(torch.ones(1, 6, dtype=torch.long), block_size=2)[0]
        self.assertEqual(visible[0].tolist(), [True, False, False, False, False, False])
        bd = block_diffusion_visibility(torch.ones(1, 6, dtype=torch.long), block_size=2)[0]
        self.assertEqual(visible[2].tolist(), bd[2].tolist())
        self.assertEqual(visible[4].tolist(), bd[4].tolist())

    def test_reanchor_keeps_anchor_column_for_non_anchor_rows(self):
        bd = block_diffusion_visibility(torch.ones(1, 6, dtype=torch.long), block_size=2)[0]
        reanchor = reanchor_visibility(torch.ones(1, 6, dtype=torch.long), block_size=2)[0]
        self.assertTrue(bd[3, 2])
        self.assertTrue(reanchor[3, 2])

    def test_non_anchor_rows_match_bd(self):
        attention = torch.ones(1, 6, dtype=torch.long)
        bd = block_diffusion_visibility(attention, block_size=2)
        reanchor = reanchor_visibility(attention, block_size=2)
        anchors = anchor_rows(attention, block_size=2)
        self.assertTrue(torch.equal(bd[~anchors], reanchor[~anchors]))

    def test_padding_safety(self):
        visible = block_diffusion_visibility(torch.tensor([[1, 1, 1, 0, 0]]), block_size=2)[0]
        self.assertFalse(visible[3].any())
        self.assertFalse(visible[:, 3].any())
        self.assertFalse(visible[4].any())
        self.assertFalse(visible[:, 4].any())

    def test_first_valid_token_anchor(self):
        anchors = anchor_rows(torch.tensor([[0, 1, 1, 1, 1]]), block_size=2)
        self.assertEqual(anchors.tolist(), [[False, True, False, False, False]])

    def test_fixed_position_anchor(self):
        anchors = anchor_rows(torch.tensor([[1, 1, 1, 1, 1]]), block_size=2, anchor_policy="fixed_position", anchor_index=4)
        self.assertEqual(anchors.tolist(), [[False, False, False, False, True]])

    def test_block_start_each_block_control(self):
        anchors = anchor_rows(torch.tensor([[1, 1, 1, 1, 1]]), block_size=2, anchor_policy="block_start_each_block")
        self.assertEqual(anchors.tolist(), [[True, False, True, False, True]])

    def test_block_end_each_block_control(self):
        anchors = anchor_rows(torch.tensor([[1, 1, 1, 1, 1]]), block_size=2, anchor_policy="block_end_each_block")
        self.assertEqual(anchors.tolist(), [[False, True, False, True, True]])

    def test_additive_mask_shape_and_values(self):
        visible = torch.tensor([[[True, False], [True, True]]])
        additive = visibility_to_additive_mask(visible, dtype=torch.float32)
        self.assertEqual(tuple(additive.shape), (1, 1, 2, 2))
        self.assertEqual(additive[0, 0, 0, 0].item(), 0.0)
        self.assertLess(additive[0, 0, 0, 1].item(), -1e20)

    def test_build_visibility_dispatch(self):
        attention = torch.ones(1, 4, dtype=torch.long)
        self.assertTrue(torch.equal(build_visibility_mask("ar", attention, 2), causal_visibility(attention)))
        self.assertTrue(torch.equal(build_visibility_mask("bd", attention, 2), concat_block_diffusion_visibility(attention, 2)))
        self.assertTrue(torch.equal(build_visibility_mask("reanchor", attention, 2), concat_reanchor_visibility(attention, 2)))


if __name__ == "__main__":
    unittest.main()
