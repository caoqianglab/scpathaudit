# Correction bounds and method use

English · [中文说明](#中文说明) · [Project overview](../README.md)

Three scripts test which changes in predicted expression differences are feasible when each specimen must have a single score across all comparisons. A fourth script tests whether methods used more often have higher recovery scores. Each script takes precomputed values. None requires a count matrix or model training.

For a single set of contrasts without archived summaries, use the [five-column input for correction bounds](../docs/bounds_en.md).

## Run the synthetic examples

Download the full repository and run these commands from the directory containing `pyproject.toml`. The wheel alone does not include this folder.

```shell
python -m pip install .
python analysis/solve18.py --demo --out demo_loss
python analysis/check_studies.py --demo --out demo_studies
python analysis/check_geometry.py --demo --out demo_geometry
python analysis/use_recovery.py --demo
```

Choose a new, nonexistent directory for each `--out`. The first three scripts print `SYNTHETIC DEMO` and write UTF-8 tab-separated tables. The last prints JSON directly. The examples illustrate the calculations using synthetic data.

In `demo_loss/witness18.tsv`, three specimens are each compared with two others. Both layouts use the same six combinations of observed contrast, initial prediction and proposed increment. The two smaller increments occupy one row in the first layout and opposite corners of a two-by-two block in the second.

| Layout | Independent error `pair1` | Shared-score error `graph1` | Maximum skill with shared scores `1 − graph1` |
| --- | ---: | ---: | ---: |
| `row` | 0.0625 | 0.0625 | 0.9375 |
| `diagonal` | 0.0625 | 0.1250 | 0.8750 |

The independent ceiling is 0.9375 in both layouts. With one score per specimen, a target of 0.90 is feasible only in the first layout. These retrospective bounds require the observed contrasts. Reaching a feasible target in new data also requires a correction rule and independent evaluation.

## Prepare input tables

Use `--input` in place of `--demo`. Supply UTF-8 TSV files and keep identifiable records and outputs outside the repository. The paths below are illustrative. The prefix `../` denotes the parent directory. The optimization scripts are designed for small sets of specimen comparisons. Creating a pair for every two cells can exhaust memory.

### 1. Check study summaries

```shell
python analysis/check_studies.py --input ../study_tables --out ../study_check
```

Put `pairs.tsv`, `scores.tsv` and `limits.tsv` in the same directory. Each file needs `study` (study ID), `test` (comparison), `axis` (expression score), `method` (prediction method) and `scope`. The script selects rows with `scope` equal to `tissue`. For these rows, the combinations of the other four fields must match across all three files.

| File | Additional columns | Meaning |
| --- | --- | --- |
| `pairs.tsv` | `left, right, raw, d, step, e1, e2, e3` | One row per specimen pair. Subtract the right score from the left. Here `raw` is the initial predicted contrast and `d` is the observed contrast. The median of the three proposed increments is `step`. |
| `scores.tsv` | `patients, pairs, raw, room` | One row per group. Record the patient count, pair count, initial aggregate skill and maximum gain under independent correction. |
| `limits.tsv` | `coherent, cycle_rank` | One row per group. Record the maximum skill under shared scores and the number of independent cycles. |

Each pair has an allowed interval with endpoints `raw` and `raw + step`. Use distinct specimen IDs for separate biopsies, even within a patient. Exclude duplicate pairs and self-comparisons. Both the observed and initial contrasts must be consistent with a set of specimen scores.

In `study_graphs.tsv`, `cost` is the difference between the maximum independent gain (`pair_gain`) and the maximum gain with shared scores (`donor_gain`). The retained fraction (`retained`) is blank when `pair_gain` is at most 1e-9. The column `LP_difference` reports the absolute difference between two linear programs for the same cost.

### 2. Assess sensitivity to specimen selection

```shell
python analysis/check_geometry.py --input ../study_tables --study synthetic --test example --method model --axis score --check-intervals --out ../geometry_check
```

Replace the four synthetic labels with the identifiers of a single tissue comparison. Specify `--axis` if multiple scores match. The left and right specimen sets must be disjoint, with at least two specimens per set and exactly one row for every cross-group pair.

- Add `policy` and `constant` to `pairs.tsv`. These are the predicted contrasts **after** selective and fixed-step correction, respectively. Each of `e1, e2, e3` must also be expressible as differences between specimen values.
- With `--check-intervals`, supply `intervals.tsv` with the five grouping fields plus `against, lo, hi`. Use one row for each comparator, `raw` and `constant`. The bounds are the 2.5th and 97.5th percentiles of the selective rule’s skill minus the comparator’s skill.
- The script omits each specimen in turn and resamples specimens with replacement within each group. A pair’s weight is the product of its two specimen multiplicities. For an interval check, match the specimen ordering, seed and draw count used to compute the saved percentiles. The study used the default seed and 4,000 draws. The demo uses 32. For a quick check, omit `--check-intervals` and use `--draws 10`.

The file `proposal_geometry.tsv` compares the three proposals, their median and their mean. The file `optimal_face.tsv` gives the range of each contrast among solutions at the optimum within numerical tolerance. Use `lp_certificate.tsv` and `lp_multipliers.tsv` to inspect the linear program. The files `donor_deletion.tsv`, `graph_resampling.tsv` and `graph_summary.tsv` contain the omission results, resampling results and summary statistics. A zero observed magnitude makes relative error undefined. Negligible independent gain yields `nan` for the retained fraction.

### 3. Compare errors across measurement splits

```shell
python analysis/solve18.py --input ../validation --out ../loss_check
```

The study used seven methods and 31 splits. Smaller sets are supported.

| File | Required columns | One row per |
| --- | --- | --- |
| `predictions.tsv` | `study, method, i, j, raw, step` | Study, method and ordered specimen pair. Give the initial prediction for specimen i minus j and its permitted signed increment. All methods within a study must use the same pairs. |
| `halves.tsv` | `study, index, split, A, B, full` | Study, specimen and split. The scores `A` and `B` use separate cell subsets. The pooled score is `full`. |

Use consecutive specimen indices starting at zero, aligned with `i` and `j`. Each split must include the same specimens exactly once. Split IDs must be nonnegative integers including zero. The script evaluates `A` and `B` at every split and `full` once at split zero.

In `fits.tsv`, the prefixes `raw`, `pair` and `graph` denote initial predictions, independent clipping and the shared-score optimum. Suffixes `1` and `2` identify the residual L1 and L2 norms divided by the corresponding observed norms. Lower values indicate smaller errors. The two joint optima are computed separately. For `raw` and `pair`, `BC` is total absolute error divided by the sum of absolute observed and predicted values. The column suffix `SM` denotes symmetric mean absolute percentage error expressed as a ratio. Independent clipping does not separately optimize these measures. Use `viol` and `gap` to check feasibility and numerical accuracy of the quadratic optimization. The file `witness18.tsv` always contains the synthetic comparison above.

### 4. Compare reported use with recovery

```shell
python analysis/use_recovery.py --input ../method_scores.tsv
```

Supply a single file with exactly three columns in this order, `method`, `count`, `skill`. Include one row per method for 3–8 distinct methods. Use positive counts or weights and finite, comparable scores. Each numeric column must vary. Keep the method as the unit of analysis.

The JSON output gives Spearman’s `rho` and the use-weighted mean skill minus the unweighted mean (`advantage`). The script permutes method labels exhaustively. The two-sided reference proportions `p_reference` and `advantage_reference_p` assume exchangeability of the use weights across methods. The four-method demo yields 24 permutations and `rho` ≈ 0.3162. An association at the method level cannot establish a causal effect of adoption.

---

## 中文说明

[项目首页](../README.md#中文) · [通用校正上限工具](../docs/bounds_zh.md)

前三个脚本核对校正上限。同一份标本参与多组比较时，每次都必须使用同一个分数，因此逐对可行的改动未必能同时实现。第四个脚本检验文献中采用较多的方法是否具有较高的表达恢复得分。四个脚本均使用已计算好的数值，无需下载单细胞矩阵或重新训练模型。

若手上只有一组差值，没有既往汇总表，可直接使用上方通用工具的五列输入格式。

### 运行合成示例

下载完整仓库，进入含有 `pyproject.toml` 的根目录，在同一个 Python 环境中执行以下命令。单独安装 wheel 不含本目录。

```shell
python -m pip install .
python analysis/solve18.py --demo --out demo_loss
python analysis/check_studies.py --demo --out demo_studies
python analysis/check_geometry.py --demo --out demo_geometry
python analysis/use_recovery.py --demo
```

每次运行都为 `--out` 指定一个尚不存在的新目录。前三个脚本成功运行后显示 `SYNTHETIC DEMO`，并写入 UTF-8 编码的制表符分隔表格。最后一个脚本直接显示 JSON 结果。合成示例用于核对计算过程。

打开 `demo_loss/witness18.tsv`。三份标本分别与另外两份标本比较。两种方案使用相同的六组实测差值、初始预测差值和建议增量。两个较小的增量在第一种方案中位于同一行，在第二种方案中位于一个二行二列区域的对角线上。

| 分配方式 | 逐对误差 `pair1` | 共享分数误差 `graph1` | 共享分数下的最高得分 `1 − graph1` |
| --- | ---: | ---: | ---: |
| 同一行 `row` | 0.0625 | 0.0625 | 0.9375 |
| 对角线 `diagonal` | 0.0625 | 0.1250 | 0.8750 |

两种方案的逐对上限均为 0.9375。要求每份标本使用同一个分数后，只有第一种方案能在数学上达到 0.90。计算上限需要已知的实测差值。要在新数据上达到目标，还需确定具体的校正规则并进行独立验证。

### 准备自己的表格

使用 `--input` 时省略 `--demo`。只使用获准分析的 UTF-8 TSV 文件。含标本标识的输入和结果请保存在仓库外。以下路径为示例，`../` 表示仓库的上一级目录。优化脚本适合小规模标本比较，逐一列出所有细胞对可能耗尽内存。

#### 1. 核对各项研究的汇总结果

```shell
python analysis/check_studies.py --input ../study_tables --out ../study_check
```

将 `pairs.tsv`、`scores.tsv` 和 `limits.tsv` 放在同一目录。三张表均须包含研究编号 `study`、比较名称 `test`、表达评分名称 `axis`、预测方法 `method` 和验证范围 `scope`。程序筛选 `scope` 为 `tissue` 的记录。三张表中其余四列的分组组合须一致。

| 文件 | 另需列 | 含义 |
| --- | --- | --- |
| `pairs.tsv` | `left, right, raw, d, step, e1, e2, e3` | 每行一对标本，差值按左侧减右侧计算。`raw` 为初始预测差值，`d` 为实测差值，`step` 为三项建议增量的中位数。 |
| `scores.tsv` | `patients, pairs, raw, room` | 每组一行，依次为人数、配对数、初始汇总得分和逐对独立校正时的最高增益。 |
| `limits.tsv` | `coherent, cycle_rank` | 每组一行，依次为共享分数下的最高得分和独立环路数。 |

每对标本的允许区间以 `raw` 和 `raw + step` 为端点。同一患者的不同活检应使用不同标本编号。排除重复比较和自身比较。实测差值和初始预测差值须各自能由一套标本分数相减得到。

在 `study_graphs.tsv` 中，`cost` 是逐对最高增益 `pair_gain` 与共享分数下的最高增益 `donor_gain` 之差。当 `pair_gain` 不超过 1e-9 时，保留比例 `retained` 留空。`LP_difference` 为两种线性规划计算同一代价所得结果的绝对差。

#### 2. 检查标本选择对结果的影响

```shell
python analysis/check_geometry.py --input ../study_tables --study synthetic --test example --method model --axis score --check-intervals --out ../geometry_check
```

将四个合成标识替换为一组组织留出比较对应的标识。若匹配多项评分，须用 `--axis` 指定其中一项。左右两组标本不得重叠，每组至少两份标本，组间每一对必须且只能出现一次。

- 在上述 `pairs.tsv` 中增加 `policy` 和 `constant` 两列，分别填写选择性校正和固定步长校正**后的预测差值**。三项建议增量 `e1, e2, e3` 也须各自能用一组标本值相减得到。
- 传入 `--check-intervals` 时需提供 `intervals.tsv`。除五个分组字段外，另需 `against, lo, hi`。初始预测 `raw` 和固定步长校正 `constant` 各占一行。`lo, hi` 为选择性校正得分减去相应对照得分的第 2.5 和第 97.5 百分位数。
- 程序逐一删除标本，并在两组内分别有放回抽样。每对标本的权重为两份标本抽中次数的乘积。核对已保存的区间时，须保持标本排序、随机种子和抽样次数一致。研究复算使用默认种子和 4,000 次抽样，合成示例默认 32 次。快速试跑时可省略 `--check-intervals`，并使用 `--draws 10`。

`proposal_geometry.tsv` 比较三项建议增量及其中位数和均值。`optimal_face.tsv` 给出数值容差内最优解中各对差值的取值范围。`lp_certificate.tsv` 和 `lp_multipliers.tsv` 用于核对线性规划。`donor_deletion.tsv`、`graph_resampling.tsv` 和 `graph_summary.tsv` 分别记录删除、重复抽样和汇总结果。实测差值的绝对值之和为零时，相对误差无定义。逐对增益为零或极小时，保留比例记为 `nan`。

#### 3. 在不同细胞划分下复算两类误差

```shell
python analysis/solve18.py --input ../validation --out ../loss_check
```

研究复算使用七种方法和 31 次划分。脚本也支持更少的方法和划分。

| 文件 | 必需列 | 每行内容 |
| --- | --- | --- |
| `predictions.tsv` | `study, method, i, j, raw, step` | 某研究、某方法下标本 i 减 j 的初始预测差值和允许的有符号增量。同一研究内各方法的配对集合须一致。 |
| `halves.tsv` | `study, index, split, A, B, full` | 某研究、某份标本在一次划分中的分数。`A` 和 `B` 来自分开的测量细胞，`full` 为合并测量分数。 |

标本编号 `index` 从零连续编号，与 `i` 和 `j` 对应。每次划分均须包含相同的标本，每份标本恰好出现一次。`split` 使用非负整数，须包括零。程序每次都计算 `A` 和 `B`，在零号划分额外计算一次 `full`。

`fits.tsv` 中，前缀 `raw`、`pair` 和 `graph` 依次对应初始预测、逐对截断和共享分数下的最优解。后缀 `1` 和 `2` 分别表示残差向量的 L1 和 L2 范数除以实测向量相应的范数，越小越好。两类误差分别求解联合最优值。对于 `raw` 和 `pair`，`BC` 为总绝对误差除以实测值和预测值的绝对值总和，`SM` 为按比值表示的对称平均绝对百分比误差。逐对截断未单独优化这两项指标。`viol` 和 `gap` 用于检查二次优化的约束和数值精度。`witness18.tsv` 始终为本页开头的合成示例。

#### 4. 比较文献采用情况与表达恢复得分

```shell
python analysis/use_recovery.py --input ../method_scores.tsv
```

输入单个文件，严格按 `method`、`count`、`skill` 的顺序设置三列。纳入 3 至 8 种方法，每种方法占一行且名称唯一。采用次数或权重须为正数，得分须为可比的有限数值。两列数值都应有变化。分析单位为方法，勿按采用次数复制行。

JSON 输出中的 `rho` 为 Spearman 秩相关系数，`advantage` 为按采用情况加权的平均得分减去等权平均得分。程序穷举所有方法标签的排列。双侧参考比例 `p_reference` 和 `advantage_reference_p` 以各方法的采用权重可交换为前提。四种方法的示例共有 24 种排列，`rho` 约为 0.3162。方法层面的关联无法确定采用行为的因果效应。
