# MSC-DTI 实验记录

[项目首页](../README.md) · [English overview](../README.en.md) · [十折成绩](historical_yamanishi_protein_coldstart.csv) · [划分统计](split_audit.csv)

本页提供两类可核算的记录。十折成绩来自一次历史实验，划分统计来自四个基准的存档数据。两类记录的折号都从 0 开始，现有资料无法确认对应折的样本完全相同。

## 数据规模与任务

| 数据集 | 预测关系 | 药物数 | 靶点数 | 正例 | 采样负例 | 每种设置的折数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yamanishi-08 | 相互作用 | 791 | 989 | 5,127 | 51,270 | 10 |
| Hetionet | 相互作用 | 1,384 | 5,763 | 49,942 | 499,420 | 10 |
| Activation | 激活 | 1,426 | 281 | 1,913 | 19,130 | 5 |
| Inhibition | 抑制 | 14,049 | 1,088 | 21,055 | 210,550 | 5 |

四个数据集共 **858,407 条配对记录**，其中 78,037 条为正例，780,370 条为从未知组合中采样的负例。各数据集只计一次，跨数据集未去重。未知组合可能包含尚未发现的相互作用。激活与抑制分别训练，激活任务中的负例也可能没有明确的抑制证据。

## 如何检查冷启动划分

[划分统计](split_audit.csv)每行对应一个外层折。每种设置有 10 + 10 + 5 + 5 = 30 折，合计 90 折。这里统计的是数据划分，不能据此推断模型训练次数。

| 设置 | 检查条件 | 通过折数 |
| --- | --- | ---: |
| 常规划分 `warm_start` | 测试集的每个药物 ID 和靶点 ID 都在训练集中出现过 | 30 / 30 |
| 药物冷启动 `drug_coldstart` | `shared_drug_ids` 等于 0 | 30 / 30 |
| 蛋白冷启动 `protein_coldstart` | `shared_target_ids` 等于 0 | 30 / 30 |

以 Yamanishi-08 蛋白冷启动第 0 折为例，外层训练集有 50,913 对，测试集有 5,484 对，其中 386 对为正例。测试集的 99 个靶点 ID 均未在该折的训练集中出现。

- `train_pairs` 包括后续可用于验证的样本。`test_drugs` 和 `test_targets` 分别为测试集中不同的药物和靶点 ID 数。
- `shared_drug_ids` 和 `shared_target_ids` 统计外层训练集与测试集的 ID 交集大小。不同 ID 仍可能对应相同的分子结构或相近的蛋白序列。
- 公开表格只含计数。可据此核对各折的规模和交集统计，重新计算交集需要原始 ID。

## Yamanishi-08 蛋白冷启动

在仓库根目录运行 `python results/summarize.py`，即可用 [CSV](historical_yamanishi_protein_coldstart.csv) 中保留四位小数的成绩重算下表。每折等权，样本标准差使用分母 9。

| 指标 | 十折均值 | 样本标准差 | 最低折 | 最高折 |
| --- | ---: | ---: | ---: | ---: |
| AUPR | 0.88418 | 0.03187 | 0.8293（折 3） | 0.9238（折 8） |
| AUROC | 0.95847 | 0.01358 | 0.9388（折 3） | 0.9784（折 8） |

历史脚本将 `average_precision_score` 记为 AUPR。该指标按召回率增量对精确率加权，与梯形积分的计算方式有别。

**如何解读这些成绩**　旧脚本按验证集表现选择模型，但也在每轮读取测试集 AUPR 来决定早停，可能导致乐观偏差。研究版已改用验证集选模和早停。历史记录无法唯一确定当时的分类头、权重与代码版本，表中成绩仅代表归档实验。公开脚本只复算统计量，不重新训练模型。

## 原始实验对比图

以下三张图保留原始标签与比例。仅 Yamanishi-08 蛋白冷启动的 MSC-DTI 成绩有逐折记录可供核对。其他柱形和误差线缺少相应的逐折数据，误差线定义也未确认。各面板的纵轴范围不同，请结合刻度阅读。

### Yamanishi-08

上排为 AUROC，下排为 AUPR。三组从左至右依次为常规划分、药物冷启动和蛋白冷启动。右侧两组图中的 MSC-DTI 柱形对应上表的实验设置。

![Yamanishi-08 各模型在三种划分下的 AUROC 与 AUPR](../figures/02-yamanishi.png)

### Hetionet

图中五种方法在药物冷启动下的 AUPR 均低于蛋白冷启动。对于这个数据集，预测未见过的药物组合更具挑战。

![Hetionet 各模型在三种划分下的 AUROC 与 AUPR](../figures/03-hetionet.png)

### Activation 与 Inhibition

上排为激活，下排为抑制。左列为 AUPR，右列为 AUROC。两个任务中，MSC-DTI 在蛋白冷启动下的 AUPR 都是三种设置中最低的。

![激活与抑制任务的独立评测结果](../figures/04-moa.png)

## Sources

- 基准表格和分子编码器来自 [CSUBioGroup/DTIAM 的固定版本](https://github.com/CSUBioGroup/DTIAM/tree/61d68b8148a86b2aea657a3e9d707a491de70ad8)。MSC-DTI 使用 M3Mol 作为项目内名称，沿用 BerMol 的原始预训练权重，未进行额外预训练。
- 蛋白表示使用 [ESM-2](https://github.com/facebookresearch/esm)，Morgan 指纹使用 [RDKit](https://www.rdkit.org/) 生成。
- [DTIAM 的 Apache 2.0 许可与版权声明](../licenses/DTIAM-Apache-2.0.txt)适用于对应的上游材料。
