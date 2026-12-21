# MSC-DTI · 药物与靶点相互作用预测

[English](README.en.md) · [门控融合](msc_dti/fusion.py) · [双向交叉注意力](msc_dti/interaction.py) · [十折结果](results/historical_yamanishi_protein_coldstart.csv) · [实验图集](results/README.md)

**当训练数据里没有某个蛋白靶点时，模型还能识别哪些药物可能与它相互作用吗？**

MSC-DTI 是一个用 PyTorch 实现的多模态预测模型。它读取药物的 SMILES 和蛋白质序列，融合分子局部结构与整体指纹，再通过双向交叉注意力为药物–靶点对打分。项目覆盖相互作用、激活和抑制三类预测任务。

在 **Yamanishi-08 蛋白冷启动** 的历史十折实验中，平均精度（AUPR）为 **0.8842**，AUROC 为 **0.9585**。旧脚本用测试集平均精度决定早停，结果可能偏高。[查看逐折数据和评估限制](results/README.md)

| 工程问题 | 实现与核验 |
| --- | --- |
| 如何融合局部和整体结构？ | 对每个分子 token 的每个通道学习门控系数，按需混合 M3Mol 表征与 Morgan 指纹。 |
| 如何控制双向注意力的参数量？ | 两个方向共用四头注意力的查询、键、值和输出投影。与两套独立的 768 维投影相比，少用 **2,362,368 个参数**。 |
| 冷启动测试是否包含训练时见过的实体？ | 核查 4 个数据集的 [90 个外层折](results/split_audit.csv)。药物、靶点冷启动各 30 折，对应实体的训练与测试 ID 交集均为 0。 |

## 模型如何处理一个药物–靶点对

![MSC-DTI 的双分支特征提取、门控融合、共享双向交叉注意力与单分类头](figures/architecture.svg)

1. **药物分支**　M3Mol 为每个分子 token 生成 768 维向量。将半径 2 的 2,048 位 Morgan 指纹投影到 768 维，再由[门控融合模块](msc_dti/fusion.py)决定各位置保留两种特征的比例。
2. **蛋白分支**　取 ESM-2 第 33 层的残基表示，按序列顺序最多保留 1,022 个残基。两条分支各用两层一维卷积提取局部特征，输出通道数均为 768。
3. **交互与预测**　[共享注意力模块](msc_dti/interaction.py)让药物 token 查询蛋白残基，再让残基反向查询药物 token。两侧分别将卷积和注意力输出等权相加，用掩码排除补齐位置，经最大池化和拼接得到 1,536 维向量。默认分类头有一个 512 维隐藏层，DTI 另保留 1,024 → 512 的双隐藏层版本。

相互作用、激活和抑制按数据集分别训练二分类器。M3Mol 是项目内的药物编码器名称，使用 [DTIAM 提供的 BerMol](https://github.com/CSUBioGroup/DTIAM/tree/61d68b8148a86b2aea657a3e9d707a491de70ad8/code/BerMol) 原始预训练权重。下游训练使用冻结的分子和蛋白特征。

## 十折结果与泛化评估

![Yamanishi-08 蛋白冷启动逐折成绩与均值](figures/protein-coldstart.svg)

| 历史指标 | 十折均值 ± 样本标准差 | 最低折 → 最高折 |
| --- | ---: | ---: |
| AUPR（平均精度） | 0.88418 ± 0.03187 | 0.8293 → 0.9238 |
| AUROC | 0.95847 ± 0.01358 | 0.9388 → 0.9784 |

上图按[逐折记录](results/historical_yamanishi_protein_coldstart.csv)绘制。数据集按 1∶10 的比例为正例配入从未知组合中抽取的负例。每折对测试集中的全部配对统一计算指标。AUPR 采用 `average_precision_score` 的定义，反映高分候选中正例的集中程度。它在第 3 折和第 8 折之间相差 0.0945，波动比 AUROC 更大。

研究版已改用验证集选模和早停，尚未按新流程重新跑完十折。历史记录无法确定当时使用的分类头。

**冷启动检查**　以 Yamanishi-08 的蛋白冷启动第 0 折为例，测试集含 5,484 对样本，涉及的 99 个靶点 ID 均未在训练集中出现。不同 ID 仍可能对应相同或近似序列。四个数据集合计 858,407 条配对记录，完整规模、划分检查和原始实验对比图见[实验说明](results/README.md)。

## 本地运行

在仓库根目录运行以下命令，只需 Python 标准库即可从 CSV 重新计算均值与样本标准差。

```sh
python results/summarize.py
```

运行核心模块需要 PyTorch。以下示例在 CPU 上使用合成输入，分别验证门控融合和交叉注意力。测试覆盖变长批次、掩码、双向参数共享与梯度传播。

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

```text
Fused drug tokens: (2, 7, 768)
Pooled pair vectors: (2, 1536)
Shared projection parameters: 2,362,368
```

本仓库公开两个核心模块、[示例](demo.py)、[测试](tests/test_blocks.py)及汇总数据。完整训练流程、原始样本、特征缓存和模型权重未发布。示例检查张量计算，不生成真实药物预测。

[数据和软件来源](results/README.md#sources) · [上游许可说明](licenses/DTIAM-Apache-2.0.txt)
