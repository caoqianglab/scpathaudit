# scpathaudit

**Cao Qiang's Lab** · Python ≥ 3.10 · [MIT](LICENSE) · [English](#english) · [中文](#中文) · [Figures / 双语矢量图](docs/workflows.pdf)

## English

### Evaluating expression contrast fidelity in single-cell reference mapping

A reference map can preserve the direction of an expression difference while reducing its magnitude. For example, a measured difference of four units between two regions of cartilage may shrink to two after mapping. **scpathaudit** measures how much of a difference is retained, separates three sources of absolute error and calculates the highest fidelity attainable under specified correction limits.

[User guide](docs/guide_en.md) · [Correction bounds](docs/bounds_en.md) · [Companion analyses](analysis/README.md) · [Python wheel](packages/scpathaudit-0.7.1-py3-none-any.whl)

![Six validation folds across four studies and two tissues. Training and held-out cells follow separate paths until observed and predicted panel scores are compared.](docs/holdout_en.png)

**Figure 1. Study and tissue holdouts.** Each row in **a** represents one validation fold. Blue cells mark the studies withheld from training. In **b**, the model learns a projection from training cells, then maps cells from unseen donors. The six target genes are excluded from the predictor matrix and its normalization denominator. Their measured expression in held-out cells provides the reference for evaluation. All figures use synthetic examples.

### Installation and demonstration

Download and extract the repository. In a fresh Python 3.11 environment, run the following commands from the directory containing `pyproject.toml`. Use a new output directory for each run.

```bash
python -m pip install .
python -m scpathaudit.cli --version
python -m scpathaudit.cli demo --out quick
```

The demonstration generates 288 cells across 24 libraries, four studies and two tissues. Check training and test assignments in `quick/folds.tsv` and study-level results in `quick/studies.tsv`. The `study` and `tissue` rows represent strict holdouts. The additional mixed settings help separate the effects of fitting the projection and selecting the reference cells.

### Paired contrasts and error decomposition

If you already have measured and predicted regional scores, start with [paired.tsv](examples/paired.tsv). For each donor, the program subtracts the right regional score from the left. The two region labels specify the order of subtraction.

```bash
python -m scpathaudit.cli pairs --input examples/paired.tsv --positive left --negative right --out paired01
```

![Regional scores become donor-level contrasts. A loses two units, B gains one, C reverses direction and D agrees exactly.](docs/contrast_en.png)

**Figure 2. From regional measurements to a fidelity score.** Panel **a** defines the calculation, **b** compares observed and predicted differences and **c** partitions the absolute error. Donor C illustrates why direction matters. The contrast changes from +2 to −1. The decrease in magnitude contributes one unit of error and the sign reversal adds two.

The fidelity score is one minus the sum of absolute errors divided by the sum of absolute observed contrasts. The four donors contribute 6 units of error against an observed magnitude of 10. The score of **0.40** corresponds to a 40% reduction in absolute error relative to predicting zero for every contrast.

| Output in `paired01/error_budget.tsv` | Value | Interpretation |
|---|---:|---|
| `attenuation` | 0.30 | Loss from reduced magnitude |
| `overshoot` | 0.10 | Loss from increased magnitude |
| `reversal` | 0.20 | Additional loss from opposite signs |
| `skill` | **0.40** | One minus the three normalized losses |

Inspect `paired01/donors.tsv` for individual contrasts. The score can be negative and is undefined when all observed contrasts are zero. For a fixed nonzero set of observed contrasts, the score ranks methods in the same order as mean absolute error. The decomposition shows how the errors differ.

### Correction bounds with shared specimens

A specimen may appear in several comparisons. Can every pair reach its own optimum while each specimen retains one score? The first command evaluates two assignments of the same six permitted increments. The second reads the diagonal assignment from [contrasts.tsv](examples/contrasts.tsv).

```bash
python -m scpathaudit.bounds
python -m scpathaudit.bounds --input examples/contrasts.tsv
```

![Five specimens form six comparisons. Both layouts have a pairwise bound of 0.9375. Requiring one score per specimen lowers the diagonal layout's bound to 0.8750.](docs/bounds_en.png)

**Figure 3. Feasibility of simultaneous correction.** In **a**, solid and dashed edges permit increases of 1.0 and 0.5 units, respectively. In **b**, the pairwise upper bound is 0.9375 in both layouts. The row layout allows all optima to coexist. In the diagonal layout, the optima for A and B imply opposite orderings of X and Y. Enforcing consistency costs 0.0625, reducing the joint bound to **0.8750**.

A target of 0.90 is therefore feasible in the row layout and infeasible in the diagonal layout. The bounds require observed differences. They establish feasibility for the specified intervals. Performance on new specimens requires independent evaluation of a correction rule. See the [derivation and input format](docs/bounds_en.md).

### Comparing methods

After running the demonstration, compare ordinary principal component analysis with a version that scales each cell's coordinates to unit length. The two methods use the same input, folds and prediction rule.

```bash
python -m scpathaudit.compare --input quick/input --panels quick/input/panels.tsv --features 40 --dimensions 8 --neighbors 10 --map-k 10 --methods pca unit --out mini
```

Review `mini/studies.tsv` by study and method. See the [user guide](docs/guide_en.md) for Harmony, Scanorama and scVI, the [mapping procedures](docs/integrations.md) for adapter details and the [analysis scripts](analysis/README.md) for the relationship between method use and recovery. To run the [tests](tests), install `python -m pip install ".[test]"` and run `python -m pytest -q -rs`.

The public package **0.7.1** builds on research version 0.7.0. Use `scpathaudit.bounds` for Figure 3. The earlier `donor_capacity` function uses a different update rule. The repository contains synthetic demonstrations and excludes patient records and restricted database exports. Expression recovery and clinical grading require separate validation.

---

## 中文

### 单细胞参考映射中表达差异的保真度评估

同一位供者的两处软骨组织，实测表达评分相差 4 分，映射到参考图谱后，预测值相差 2 分。模型保留了差异方向，但把差距缩小了一半。**scpathaudit** 用于量化表达差异保留的程度，分解绝对误差的来源，并计算给定校正范围内保真度可达到的上限。

[操作指南](docs/guide_zh.md) · [校正上限与数学推导](docs/bounds_zh.md) · [配套分析脚本](analysis/README.md#中文说明) · [Python 安装包](packages/scpathaudit-0.7.1-py3-none-any.whl)

![按研究和组织划分六次留出验证，使用训练集拟合的投影模型，比较留出集的实测评分与预测评分。](docs/holdout.png)

**图 1　按研究和组织进行留出验证。** 图 a 中每行代表一次验证，蓝色方格标记该轮留出的研究。图 b 中，程序用训练集拟合投影模型，再映射未参与训练的供者细胞。程序从预测特征和归一化分母中排除 6 个目标基因，用这些基因在留出集中的实测表达计算评分，作为检验预测结果的依据。本文档各图均采用合成示例。

### 安装与运行

下载并解压仓库，在包含 `pyproject.toml` 的目录中打开终端。建议使用独立的 Python 3.11 环境。每次运行时，请为输出目录指定一个尚未使用的名称。

```bash
python -m pip install .
python -m scpathaudit.cli --version
python -m scpathaudit.cli demo --out quick
```

演示程序生成 288 个细胞，来自 24 个文库、4 项研究和 2 类组织。打开 `quick/folds.tsv` 核对各轮训练集和验证集的划分，打开 `quick/studies.tsv` 查看各研究的结果。其中 `study` 和 `tissue` 行分别对应严格的研究留出和组织留出。其余混合设置用于区分投影拟合和参考细胞选择对结果的影响。

### 配对差值与误差分解

如果已有两个区域的实测评分和预测评分，可以直接参照 [paired.tsv](examples/paired.tsv) 整理数据。程序对每名供者分别计算左侧评分减右侧评分。参数 `positive` 和 `negative` 指定相减的顺序。

```bash
python -m scpathaudit.cli pairs --input examples/paired.tsv --positive left --negative right --out paired01
```

![将区域评分转换为供者内差值。A 的差距缩小 2，B 放大 1，C 方向反转，D 完全吻合。](docs/contrast.png)

**图 2　从区域评分计算保真度。** 图 a 给出计算流程，图 b 比较实测差值与预测差值，图 c 分解绝对误差。以供者 C 为例，实测差值为 +2，预测差值为 −1，绝对误差为 3。其中，差值幅度缩小贡献 1，方向反转额外贡献 2。

保真度得分等于 1 减去总绝对误差与实测差值绝对值之和的比值。4 名供者的总绝对误差为 6，实测差值的绝对值之和为 10，得分为 **0.40**。这表示相较于将所有差值都预测为零，绝对误差减少了 40%。

| `paired01/error_budget.tsv` 输出列 | 数值 | 含义 |
|---|---:|---|
| `attenuation` | 0.30 | 幅度缩小造成的损失 |
| `overshoot` | 0.10 | 幅度放大造成的损失 |
| `reversal` | 0.20 | 方向反转带来的额外损失 |
| `skill` | **0.40** | 1 减去上述三项归一化损失 |

在 `paired01/donors.tsv` 中可以逐一核对每名供者的差值。得分可以为负。若实测差值全部为零，得分无定义。在同一组实测差值上，只要分母大于零，保真度得分与平均绝对误差给出的算法优劣顺序一致。误差分解进一步揭示各方法的误差来源。

### 共享标本约束下的校正上限

一份标本可能同时参与多组比较。若每份标本始终只能采用一个评分，所有配对还能同时达到各自的最优值吗？第一条命令比较同一组六个允许增量的两种分配方案。第二条命令从 [contrasts.tsv](examples/contrasts.tsv) 读取对角分配方案。

```bash
python -m scpathaudit.bounds
python -m scpathaudit.bounds --input examples/contrasts.tsv
```

![五份标本形成六组比较。两种方案的逐对上限均为 0.9375，施加共享标本约束后，对角分配的联合上限降为 0.8750。](docs/bounds.png)

**图 3　校正方案的联合可行性。** 图 a 中，实线和虚线分别表示对应差值最多可增加 1.0 和 0.5。图 b 中，两种方案的逐对校正上限均为 0.9375。同行分配时，所有配对可以同时达到最优。对角分配时，要让 A 和 B 各自的配对均达到最优，X 和 Y 的评分高低顺序就会互相矛盾。共享评分带来 0.0625 的一致性代价，使联合上限降至 **0.8750**。

若目标得分为 0.90，同行分配方案在数学上可达，对角分配方案则无法达到。上限计算需要已知实测差值，用于判断给定校正范围内的可行性。实际校正规则在新标本上的表现需要独立验证。详见[数学推导与输入格式](docs/bounds_zh.md)。

### 比较不同映射方法

运行演示后，使用以下命令比较普通主成分分析与将每个细胞的主成分向量缩放至单位长度的做法。两种流程使用相同的输入数据、验证划分和预测规则。

```bash
python -m scpathaudit.compare --input quick/input --panels quick/input/panels.tsv --features 40 --dimensions 8 --neighbors 10 --map-k 10 --methods pca unit --out mini
```

在 `mini/studies.tsv` 中按研究查看各方法的表现。[操作指南](docs/guide_zh.md) 介绍 Harmony、Scanorama 和 scVI 的安装与使用，[映射方法说明](docs/integrations.md) 提供算法接入细节，[配套分析脚本](analysis/README.md#中文说明) 用于分析方法采用率与保真度的关系。运行[自动化测试](tests)时，先执行 `python -m pip install ".[test]"`，再执行 `python -m pytest -q -rs`。

公开版 **0.7.1** 基于研究版本 0.7.0 整理。复现图 3 请使用 `scpathaudit.bounds`，早期的 `donor_capacity` 函数采用另一种更新规则。仓库提供合成示例，不含患者资料和受限数据库导出文件。表达差异保真度与临床病理分级需要分别验证。
