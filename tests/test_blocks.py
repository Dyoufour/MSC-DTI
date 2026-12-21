"""Offline checks for the public MSC-DTI components."""

import unittest

import torch

from msc_dti import GatedDrugFusion, SharedCrossAttention
from msc_dti.interaction import masked_max


class FusionTests(unittest.TestCase):
    def test_zero_gate_logits_give_equal_mixing(self):
        fusion = GatedDrugFusion(channels=8, bits=16, hidden=4)
        with torch.no_grad():
            fusion.gate[2].weight.zero_()
            fusion.gate[2].bias.zero_()
        tokens = torch.randn(2, 5, 8)
        fp = torch.randn(2, 16)
        expected = (tokens + fusion.morgan_proj(fp)[:, None, :]) / 2
        torch.testing.assert_close(fusion(tokens, fp), expected)

    def test_no_broadcasting_across_molecules(self):
        with self.assertRaises(ValueError):
            GatedDrugFusion(8, 16)(torch.randn(2, 5, 8), torch.randn(1, 16))


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.module = SharedCrossAttention(channels=8, heads=2)
        self.drug = torch.randn(2, 4, 8)
        self.protein = torch.randn(2, 6, 8)
        self.dp = torch.arange(4)[None, :] >= torch.tensor([[3], [4]])
        self.pp = torch.arange(6)[None, :] >= torch.tensor([[6], [2]])

    def test_swapping_inputs_swaps_pooled_vectors(self):
        d, p = self.module(self.drug, self.protein, self.dp, self.pp).chunk(2, dim=-1)
        swapped = self.module(self.protein, self.drug, self.pp, self.dp)
        torch.testing.assert_close(swapped, torch.cat((p, d), dim=-1))

    def test_padded_batch_matches_individual_unpadded_pairs(self):
        batch = self.module(self.drug, self.protein, self.dp, self.pp)
        for i, (d, p) in enumerate(((3, 6), (4, 2))):
            single = self.module(self.drug[i:i+1, :d], self.protein[i:i+1, :p],
                                 self.dp[i:i+1, :d], self.pp[i:i+1, :p])
            torch.testing.assert_close(batch[i], single[0])

    def test_padding_cannot_win_max_pooling(self):
        values = torch.tensor([[[-3.0], [-2.0], [0.0]]])
        padding = torch.tensor([[False, False, True]])
        self.assertEqual(masked_max(values, padding).item(), -2.0)

    def test_empty_sequence_rejected_before_softmax(self):
        self.dp[0] = True
        with self.assertRaises(ValueError):
            self.module(self.drug, self.protein, self.dp, self.pp)

    def test_gradient_reaches_all_shared_projections(self):
        output = self.module(self.drug, self.protein, self.dp, self.pp)
        output.square().mean().backward()
        for param in self.module.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())


if __name__ == "__main__":
    unittest.main()
