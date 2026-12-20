# 怎样核对校正上限

设想三份标本要分别与另外两份标本比较。只看一对时，我们可以把预测差值往实测值方向推一推。但如果同一份标本出现在多组比较里，它在所有比较中都得用同一个分数。有些单独看合理的改动，拼在一起就做不到。

这三个脚本接收**已经算好的预测和测量值**。它们不需要下载单细胞矩阵，也不重新训练模型。代码沿用研究中的计算，新增了输入检查和合成示例。示例不能替代真实队列验证。

## 先跑一个不需要下载数据的例子

先下载完整仓库，进入含有 `pyproject.toml` 的根目录。在同一个 Python 环境里执行下面的命令。脚本随源代码提供，单独安装 wheel 不含这个文件夹。

```shell
python -m pip install .
python analysis/solve18.py --demo --out demo_loss
python analysis/check_studies.py --demo --out demo_studies
python analysis/check_geometry.py --demo --out demo_geometry
```

每次都指定**不存在的新目录**。如果提示目录已有文件，换一个输出目录名。运行成功后终端会显示 `SYNTHETIC DEMO`。所有表格均为 UTF-8 编码，用制表符分列。

先打开 `demo_loss/witness18.tsv`。两行使用完全相同的一组六次测量、预测与建议改动，区别在于每次改动分配给哪一对标本。

| 分配方式 | 每对单独改的误差 pair1 | 每份标本用同一个分数的误差 graph1 | 后者能达到的最高得分 1 − graph1 |
| --- | ---: | ---: | ---: |
| 同一行的两对一起改动 | 0.0625 | 0.0625 | 0.9375 |
| 改动分布在对角线上 | 0.0625 | 0.1250 | 0.8750 |

如果目标得分是 0.90，第二行允许逐对独立改动时，总分最高可达 0.9375。要求每份标本只有一个分数后，总分就达不到 0.90 了。**这些上限要用到实测答案。** 它们回答给定数据和改动范围内能否达到目标，不能预测新患者的结果。即使上限足够高，也需要一条实际有效的规则来选择改多少。

## 换成自己的表格

只使用获准在本地分析的资料。输入文件和生成的明细可能含有标本标识，请放在仓库外。以下命令中的 `../` 表示仓库的上一级目录。选择 `--input` 时不要再传 `--demo`。示例目录名可以替换为自己的路径。

### 1. 查看每项任务要付出多少一致性代价

```shell
python analysis/check_studies.py --input ../phase53 --out ../study_check
```

这个程序会核对已有的汇总数字。准备 `pairs.tsv`、`scores.tsv`、`limits.tsv`，放在同一个目录里。三张表都要有以下五列。

| 列 | 如何填写 |
| --- | --- |
| study | 研究编号 |
| test | 当前比较的名称 |
| axis | 表达评分名称 |
| method | 预测方法 |
| scope | 本程序只读取值为 tissue 的记录 |

同一研究可以有多种评分或算法。上面五列共同决定哪几行属于同一组。每组的比较边不能重复。

- `pairs.tsv` 每行一对标本。另需 `left, right, raw, d, step, e1, e2, e3` 八列。差值一律为左侧减右侧。`raw` 为初始预测差值，`d` 为实测差值。`e1, e2, e3` 是三项建议增量，`step` 为三者的中位数。每一对的允许区间由 `raw` 和 `raw + step` 两个端点确定。一个人的不同活检应使用不同的标本编号。
- `scores.tsv` 每组一行。另需 `patients, pairs, raw, room`。依次是人数、配对数、初始得分和单独校正每一对能增加的最高得分。这里的 `raw` 是汇总得分，和上一张表的逐对差值含义不同。
- `limits.tsv` 每组一行。另需 `coherent, cycle_rank`，分别为共享分数的最高得分和独立循环约束数。

输出 `study_graphs.tsv` 中，`pair_gain` 是逐对最高增益，`donor_gain` 是保留标本一致性后的最高增益。`cost` 是两者的差。若逐对增益不为正，保留比例 `retained` 不作解释。`LP_difference` 用两种写法计算同一代价并给出二者差异。

### 2. 核对两组标本之间的全部比较

```shell
python analysis/check_geometry.py --input ../phase53 --study HCA11257986 --test t_infiltration --method scVI --check-intervals --out ../geometry_check
```

这项核对针对两组**互不重叠**的标本，要求每组至少两份，组间每一对都出现一次。同一编号不能代表多份标本。程序对每个标本做一次删除分析，并在两组内分别重复抽样。一个标本被抽到多次时，相应配对的权重随之改变。

- 使用上面的 `pairs.tsv`，再加 `policy` 和 `constant` 两列。填的是选择性规则和固定步长校正**后的预测差值**，不是步长。可用 `--axis` 指定评分。
- 只有传入 `--check-intervals` 才需要 `intervals.tsv`。除五个分组字段外，文件还需 `against, lo, hi`。比较对象各用一行，`raw` 表示初始预测，`constant` 表示固定步长。`lo, hi` 为相对该对象的得分变化的 2.5% 和 97.5% 分位数。
- 复核研究中的区间时，使用原始标本顺序规则、默认随机种子和 4,000 次抽样。合成示例默认 32 次。自己检查流程时可以先用 `--draws 10` 并省略 `--check-intervals`，避免拿十次抽样的结果去比较四千次抽样的分位数。
- `proposal_geometry.tsv` 比较几种提案，`optimal_face.tsv` 给出最优解中各对能取的范围，`lp_certificate.tsv` 和 `lp_multipliers.tsv` 用于核对优化求解。`donor_deletion.tsv`、`graph_resampling.tsv`、`graph_summary.tsv` 记录删除、重复抽样及汇总结果。分母为零时无法计算相对误差。没有可恢复增益时，保留比例写为 `nan`。

### 3. 在不同测量细胞上复算两类误差

```shell
python analysis/solve18.py --input ../validation --out ../loss_check
```

在 `../validation` 中放两张表。研究复算使用七种方法和 31 次划分。脚本也接受更少的方法和划分。

| 文件 | 必需列 | 每行内容 |
| --- | --- | --- |
| predictions.tsv | study, method, i, j, raw, step | 方法对标本 i 减 j 的初始预测差值和允许的增量。每种方法的配对集合必须相同。 |
| halves.tsv | study, index, split, A, B, full | 某研究在一次划分中某份标本的分数。index 从零连续编号，与 i、j 对应。A 和 B 来自分开的测量细胞，full 是合并测量分数。 |

`split` 用非负整数编号，必须包括零。程序在每次划分中计算 A 和 B 两半，对零号划分额外计算一次 full。一次划分中的每份标本只能出现一次，所有划分都要包含同一批标本。

`fits.tsv` 的 `raw`、`pair` 和 `graph` 依次对应原始预测、逐对截断和共享分数约束下的最优解。后缀 `1` 和 `2` 分别是总绝对误差与实测总绝对值之比、残差向量长度与实测向量长度之比。数值越小越好。`BC` 和 `SM` 分别记录对称绝对误差及对称平均绝对百分比误差，均以比值表示。逐对截断不单独优化这两个对称指标。`viol` 和 `gap` 用于检查二次优化的约束和数值精度。`witness18.tsv` 始终是本页开头的数学示例。

这些程序处理预先计算好的小型比较图。不要把每一个细胞都当作一个标本构造全配对。若只想核对一组新差值的上限，不需要原报告的汇总表，请看[通用上限工具](../docs/bounds_zh.md)。

