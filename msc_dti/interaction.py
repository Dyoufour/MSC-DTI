"""Bidirectional drug–protein interaction after the two sequence CNNs."""

import math

import torch
from torch import nn


def masked_max(sequence: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    """Pool over valid query positions, even when all valid values are negative."""
    return sequence.masked_fill(padding.unsqueeze(-1), -torch.inf).max(dim=1).values


class SharedCrossAttention(nn.Module):
    """Use the same Q, K, V and output projections for both directions.

    Both sequences must have shape [batch, length, channels]. Their lengths
    may differ. A True entry in a [batch, length] mask denotes padding.
    The output is the concatenated pair representation [batch, 2 * channels].
    """

    def __init__(self, channels: int = 768, heads: int = 4):
        super().__init__()
        if channels <= 0 or heads <= 0 or channels % heads:
            raise ValueError("Positive channel count must be divisible by the number of heads")
        self.heads = heads
        self.head_dim = channels // heads
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.o_proj = nn.Linear(channels, channels)

    def _split(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def _attend(self, query, context, context_padding):
        q = self._split(self.q_proj(query))
        k = self._split(self.k_proj(context))
        v = self._split(self.v_proj(context))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Remove padded keys from the softmax denominator in every head.
        scores = scores.masked_fill(context_padding[:, None, None, :], -torch.inf)
        outputs = scores.softmax(dim=-1) @ v
        return self.o_proj(outputs.transpose(1, 2).reshape_as(query))

    def forward(self, drug: torch.Tensor, protein: torch.Tensor,
                drug_padding: torch.Tensor, protein_padding: torch.Tensor) -> torch.Tensor:
        for sequence, mask in ((drug, drug_padding), (protein, protein_padding)):
            if sequence.ndim != 3 or sequence.size(-1) != self.q_proj.in_features:
                raise ValueError("Expected [B, L, C] features with the configured channel count")
            if mask.dtype != torch.bool or mask.shape != sequence.shape[:2]:
                raise ValueError("Padding masks must be boolean with shape [B, L]")
            if mask.all(dim=1).any():
                raise ValueError("Each sequence needs at least one valid position")
        if drug.size(0) != protein.size(0):
            raise ValueError("Drug and protein batch sizes must agree")

        drug_context = self._attend(drug, protein, protein_padding)
        protein_context = self._attend(protein, drug, drug_padding)
        drug_pool = masked_max(0.5 * drug + 0.5 * drug_context, drug_padding)
        protein_pool = masked_max(0.5 * protein + 0.5 * protein_context, protein_padding)
        return torch.cat((drug_pool, protein_pool), dim=-1)
