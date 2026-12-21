"""Combine molecular token vectors and a molecule-wide Morgan fingerprint."""

import torch
from torch import nn


class GatedDrugFusion(nn.Module):
    """Learn one mixing coefficient per token and channel.

    Inputs are M3Mol features [batch, tokens, channels] and a floating-point
    Morgan bit vector [batch, bits]. The output retains the token axis.
    """

    def __init__(self, channels: int = 768, bits: int = 2048, hidden: int = 128):
        super().__init__()
        self.morgan_proj = nn.Linear(bits, channels)
        self.gate = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, tokens: torch.Tensor, fingerprint: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or fingerprint.ndim != 2 or tokens.size(0) != fingerprint.size(0):
            raise ValueError("Expected matching [B, L, C] tokens and [B, F] fingerprints")
        if tokens.size(-1) != self.morgan_proj.out_features:
            raise ValueError("Token channels must match the fingerprint projection width")
        # Broadcasting shares a single fingerprint vector across token positions.
        projected = self.morgan_proj(fingerprint).unsqueeze(1)
        weight = self.gate(tokens + projected)
        return tokens * weight + projected * (1.0 - weight)
