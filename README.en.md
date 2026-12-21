# MSC-DTI · Drug–target interaction prediction

[中文](README.md) · [Gated fusion](msc_dti/fusion.py) · [Cross-attention](msc_dti/interaction.py) · [Fold scores](results/historical_yamanishi_protein_coldstart.csv) · [Experiments](results/README.md)

**Can a model identify interactions involving a protein it never saw during training?** MSC-DTI is a PyTorch model that scores drug–target pairs using molecular substructures, whole-molecule fingerprints and protein residues. It trains a separate binary classifier on each interaction, activation or inhibition dataset.

On the historical **Yamanishi-08 protein cold-start** benchmark, average precision was **0.8842** and AUROC was **0.9585**. Each metric was calculated over all test pairs in a fold and averaged across ten folds. The earlier scripts monitored test average precision for early stopping, potentially biasing the estimates. The revised research pipeline uses validation data for both stopping and checkpoint selection. The scores below predate that change. The archived records do not identify the classifier variant.

## Architecture

![Drug and protein features, token-level fusion, bidirectional attention and binary scoring](figures/architecture.svg)

- **Local and global molecular structure.** [GatedDrugFusion](msc_dti/fusion.py) projects each radius-2, 2,048-bit Morgan fingerprint to 768 dimensions. A learned gate blends that projection with molecular tokens independently at each position and channel.
- **Residue context.** ESM-2 layer 33 produces 1,280 features per residue for up to 1,022 residues. Each sequence branch uses two 1D convolutional layers and emits 768 channels.
- **Two directions, one set of projections.** [SharedCrossAttention](msc_dti/interaction.py) lets drug tokens query residues and residues query drug tokens. Reusing all four projections saves **2,362,368 parameters** compared with two independent sets of 768-dimensional projections.
- **Pair representation.** Each branch averages its convolution and attention outputs, then applies masked max pooling. Concatenation gives a 1,536-dimensional vector. The default classifier uses a single 512-unit hidden layer. The DTI experiments also support a 1,024 → 512 variant.

M3Mol is the project name for the molecular encoder, which loads [DTIAM's original BerMol weights](https://github.com/CSUBioGroup/DTIAM/tree/61d68b8148a86b2aea657a3e9d707a491de70ad8/code/BerMol). Both pretrained encoders remain frozen for downstream training.

## Evaluation

![Historical ten-fold AUROC and average precision for Yamanishi-08](figures/protein-coldstart.svg)

| Historical metric | Mean ± sample SD | Fold range |
| --- | ---: | ---: |
| AUPR (average precision) | 0.88418 ± 0.03187 | 0.8293–0.9238 |
| AUROC | 0.95847 ± 0.01358 | 0.9388–0.9784 |

The benchmarks contain 858,407 pair records across four datasets, with ten sampled unknown pairs per observed positive. Average precision varies more across folds than AUROC. The [split audit](results/split_audit.csv) checks 90 outer folds. All 30 drug cold-start and 30 protein cold-start folds had zero shared IDs for their respective held-out entity type. Distinct IDs can still share structures or sequences.

[Dataset sizes, audit details and original comparison plots](results/README.md)

## Run locally

Recalculate the summary from the [historical CSV](results/historical_yamanishi_protein_coldstart.csv) using the Python standard library.

```sh
python results/summarize.py
```

Run the two modules independently with synthetic CPU tensors, then check masking, variable lengths, symmetry and gradients.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

The [demo](demo.py) produces fused tokens of shape `(2, 7, 768)` and pair representations of shape `(2, 1536)`. This public subset contains the two modules, tests and aggregate records. The full training pipeline, raw samples, caches and model weights remain outside the repository. The demo does not generate predictions for real molecules.

[Sources](results/README.md#sources) · [Upstream license notice](licenses/DTIAM-Apache-2.0.txt)
