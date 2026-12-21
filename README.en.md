<h1 align="center">MSC-DTI</h1>

<p align="center"><strong>Multimodal self-supervised representations and bidirectional cross-attention<br>for drug–target interaction and mechanism of action prediction</strong></p>

<p align="center">
  <a href="README.md">中文</a> ·
  <a href="#1-methods">Methods</a> ·
  <a href="#3-results">Results</a> ·
  <a href="#4-ablation-studies">Ablations</a> ·
  <a href="#code-and-data">Code and data</a>
</p>

## Abstract

Drug–target interaction (DTI) prediction asks whether a compound interacts with a protein. Mechanism of action (MoA) prediction asks how the compound affects its target, focusing here on activation and inhibition. Both tasks require generalization to drugs or proteins with no labeled pairs in the training set.

MSC-DTI combines self-supervised molecular representations, gated fusion and bidirectional cross-attention to model dependencies between molecular substructures and amino acid residues before pooling. In the historical Yamanishi-08 protein cold-start experiment, ten-fold mean AUPR was **0.8842** and AUROC was **0.9585**. Holding out drugs led to the larger drop in AUPR on both interaction datasets. Holding out proteins led to the larger drop on both mechanism datasets.

![Molecular pretraining, drug and protein encoding, bidirectional attention and prediction heads](figures/01-design.png)

**Figure 1. Proposed MSC-DTI architecture.** The upper panel shows the molecular pretraining objectives. The left branches encode molecular graphs, 3D conformations and protein sequences. On the right, substructures and residues exchange information before the DTI and MoA heads receive a shared pair representation.

> **Implementation scope**　Figure 1 shows the proposed GeoGNN branch and joint training objective. The [available training implementation](figures/architecture.svg) uses a 2D Morgan fingerprint as its second molecular input and trains separate binary classifiers for interaction, activation and inhibition. M3Mol loads the [original BerMol weights](results/README.md#sources).

## 1 Methods

### 1.1 Self-supervised molecular representations

The same chemical fragment can occur in different local environments. M3Mol represents a molecule as a sequence of radius-one Morgan substructures and applies a Transformer to encode each fragment in context.

The proposed pretraining tasks capture different aspects of the molecule. **Masked substructure modeling (MLM)** recovers hidden fragments. **Molecular context prediction (MCP)** identifies patterns of atoms and bonds in the surrounding neighborhood. **Molecular functional group prediction (MFGP)** uses the whole molecule to predict which functional groups are present. Downstream layers retain the individual fragment vectors so that each can attend to protein residues.

### 1.2 Multimodal drug representation and gated fusion

The molecular graph describes connectivity, while a 3D conformation describes spatial arrangement. In Figure 1, M3Mol supplies one vector per substructure and GeoGNN encodes the geometry of the entire molecule. After projection into a common space, a [learned gate](msc_dti/fusion.py) mixes the two inputs at each position and channel.

$$
d_i = g_i \odot h_i + (1-g_i) \odot s
$$

Here $h_i$ represents fragment $i$, $s$ is the whole-molecule vector and $g_i$ contains the gate coefficients. Each fragment receives the same global context but can retain a different proportion of its local features.

### 1.3 Residue representations and bidirectional cross-attention

ESM-2 produces one contextual embedding per residue. Separate one-dimensional convolutional branches extract local patterns without collapsing the token or residue axes. [Four-head cross-attention](msc_dti/interaction.py) then operates in both directions.

$$
\begin{aligned}
D_{\mathrm{att}} &= \mathrm{Attention}(Q_D, K_P, V_P) \\
P_{\mathrm{att}} &= \mathrm{Attention}(Q_P, K_D, V_D)
\end{aligned}
$$

Each drug fragment gathers information from relevant residues. Each residue, in turn, gathers information from the molecular fragments. The two directions share query, key, value and output projections. The representation of a given compound can therefore change with its protein partner.

### 1.4 Pair representation and prediction

Each branch averages its convolutional and attention outputs, excludes padding and applies max pooling. Concatenating the two 768-dimensional vectors yields a 1,536-dimensional pair representation. The proposed joint objective combines the losses of the DTI and MoA prediction heads.

## 2 Experimental design

Yamanishi-08 and Hetionet cover interaction prediction. Activation and Inhibition each cover a specific regulatory relationship. Each dataset contains ten sampled unknown pairs per observed positive. Unknown pairs can include unrecorded interactions, so a negative example in the activation data does not establish inhibition.

**Table 1. Entities and pairs present in the archived splits**

| Dataset | Relationship | Drugs | Targets | Positives | Sampled negatives | Folds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yamanishi-08 | Interaction | 791 | 989 | 5,127 | 51,270 | 10 |
| Hetionet | Interaction | 1,384 | 5,763 | 49,942 | 499,420 | 10 |
| Activation | Activation | 1,426 | 281 | 1,913 | 19,130 | 5 |
| Inhibition | Inhibition | 14,049 | 1,088 | 21,055 | 210,550 | 5 |

Warm start tests new pairs of previously seen entities. Drug cold start holds out every pair involving a test drug. Protein cold start does the same for test targets. The [audit of 90 outer folds](results/split_audit.csv) found no overlap in held-out entity IDs in either cold-start setting.

Positives account for about 9.1% of pairs. The primary metric is average precision, reported as AUPR by the original evaluation code. We also report AUROC. Scores are computed over all test pairs within each fold and averaged with equal weight across folds.

## 3 Results

### 3.1 Drug–target interaction prediction

On Yamanishi-08, MSC-DTI scored above all four plotted baselines on both metrics under all three splits. Relative to a warm-start AUPR of 0.941, the score fell to 0.556 for unseen drugs and 0.884 for unseen proteins (Table 2).

![Comparison of MSC-DTI with CPI-GNN, TransformerCPI, MPNN-CNN and KGE-NFM on Yamanishi-08](figures/02-yamanishi.png)

**Figure 2. Interaction prediction on Yamanishi-08.** Columns show warm start, drug cold start and protein cold start. The upper row shows AUROC and the lower row shows AUPR. Coral bars represent MSC-DTI.

The [ten archived protein cold-start folds](results/historical_yamanishi_protein_coldstart.csv) yield **0.88418 ± 0.03187 AUPR** and **0.95847 ± 0.01358 AUROC** (mean ± sample standard deviation). AUPR ranged from 0.8293 in fold 3 to 0.9238 in fold 8.

On Hetionet, all five methods again recorded their lowest AUPR on unseen drugs. For unseen proteins, KGE-NFM scored slightly higher than MSC-DTI on AUROC and the two methods had similar AUPR.

![AUROC and AUPR across the three splits on Hetionet](figures/03-hetionet.png)

**Figure 3. Interaction prediction on Hetionet.** The panels follow the same order as Figure 2. MSC-DTI had the highest plotted scores on both metrics for warm start and drug cold start.

### 3.2 Mechanism of action prediction

The pattern reversed for activation and inhibition. MSC-DTI retained most of its warm-start AUPR when evaluated on unseen drugs. Its AUPR fell more sharply on unseen proteins, where its advantage over AI-DTI was also largest.

![Activation and inhibition results for MSC-DTI and AI-DTI](figures/04-moa.png)

**Figure 4. Activation and inhibition prediction.** Rows correspond to activation and inhibition. The left column reports AUPR and the right reports AUROC. Blue bars represent MSC-DTI.

> **Evaluation limits**　Figures 2–4 show historical experiments. Only the Yamanishi-08 protein cold-start scores for MSC-DTI have matching fold-level records. Earlier scripts used test average precision for early stopping, which may bias estimates upward. The revised training loop uses validation data for stopping. The full comparisons have yet to be repeated under that protocol. [Evaluation notes](results/README.md)

### 3.3 EGFR screening case study

A single-target screen holds the protein fixed and ranks different compounds. The EGFR example pairs six historical model scores with molecular structures and docking poses.

![Six compounds with historical EGFR prediction scores and docking poses](figures/05-screening.png)

**Figure 5. Computational screening against EGFR.** The displayed scores cannot establish experimental binding affinity or pharmacological activity. The original screening weights and full workflow are unavailable in this repository.

## 4 Ablation studies

### 4.1 Molecular pretraining objectives

The Yamanishi-08 ablation removed one pretraining objective at a time. Across all three splits, removing functional group prediction (MFGP) produced the largest observed drop in AUPR. This suggests that molecule-level functional group information may complement local fragment modeling.

![Ablation of molecular pretraining objectives across three Yamanishi-08 splits](figures/06-ablation.png)

**Figure 6. Molecular pretraining ablations.** Orange represents the full configuration. Blue shows the effect of removing each indicated objective. Radial scales differ across panels. The original plot labels one axis MDP, while the method description uses MCP for context prediction. Their equivalence remains unverified.

### 4.2 Multimodal input and cross-attention

**Table 2. Historical AUPR on Yamanishi-08 by module configuration**

| Configuration | Warm start | Drug cold start | Protein cold start |
| --- | ---: | ---: | ---: |
| Neither module | 0.881 | 0.504 | 0.807 |
| Multimodal input only | 0.912 | 0.541 | 0.843 |
| Cross-attention only | 0.906 | 0.519 | 0.827 |
| **Both modules** | **0.941** | **0.556** | **0.884** |

For unseen proteins, adding cross-attention to multimodal input increased the reported AUPR from 0.843 to 0.884. Adding multimodal input to cross-attention increased it from 0.827 to 0.884. These comparisons suggest complementary roles for the two modules. Fold-level records for the ablated variants are unavailable, limiting the analysis to descriptive differences.

## 5 Discussion and conclusion

With both modules present, the gap between drug and protein cold-start AUPR on Yamanishi-08 was still 0.328. For activation and inhibition, the harder entity to generalize to was the protein. Evaluating both cold-start settings helps identify which type of unseen entity poses a challenge for each prediction task.

The current splits separate identifiers. Different IDs may still share molecular scaffolds or closely related protein sequences. Scaffold- and sequence-based splits could test whether these patterns persist for structurally more distant examples.

## Code and data

This repository provides [gated fusion](msc_dti/fusion.py) and [shared bidirectional cross-attention](msc_dti/interaction.py) in PyTorch. The [training model](results/README.md#模型实现) uses one 512-unit hidden layer by default, with a 1,024 → 512 alternative for DTI. The public [demo](demo.py) uses synthetic tensors. Full training scripts, raw samples and weights remain outside this repository.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

Run `python results/summarize.py` from the repository root to recompute the ten-fold means and sample standard deviations with the Python standard library.

[Experiment records](results/README.md) · [Sources](results/README.md#sources) · [Upstream notice](licenses/DTIAM-Apache-2.0.txt)
