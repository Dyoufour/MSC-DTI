"""Run two independent shape checks on CPU with synthetic features."""

import torch

from msc_dti import GatedDrugFusion, SharedCrossAttention


@torch.no_grad()
def main():
    torch.manual_seed(42)
    fusion = GatedDrugFusion().eval()
    attention = SharedCrossAttention().eval()

    tokens = torch.randn(2, 7, 768)
    fingerprint = torch.randint(0, 2, (2, 2048)).float()
    fused = fusion(tokens, fingerprint)

    # Stand-ins for the outputs of the two CNNs, which are outside this excerpt.
    drug = torch.randn(2, 7, 768)
    protein = torch.randn(2, 13, 768)
    drug_pad = torch.arange(7)[None, :] >= torch.tensor([[7], [5]])
    protein_pad = torch.arange(13)[None, :] >= torch.tensor([[9], [13]])
    pair = attention(drug, protein, drug_pad, protein_pad)

    print("Synthetic inputs, random weights, no interaction predictions")
    print("Fused drug tokens:", tuple(fused.shape))
    print("Pooled pair vectors:", tuple(pair.shape))
    print(f"Shared projection parameters: {sum(p.numel() for p in attention.parameters()):,}")


if __name__ == "__main__":
    main()
