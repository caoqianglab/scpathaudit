# 用自己的数据运行 scpathaudit

[English](guide_en.md) · [项目首页](../README.md#中文) · [校正上限](bounds_zh.md) · [配套分析脚本](../analysis/README.md#中文说明)

## 1　先装好环境

建议新建一个只用于这个项目的文件夹。解压仓库，在有 `pyproject.toml` 的那一层打开终端。已经安装 Python 3.11 的用户可以按系统选择一组命令。下文命令都在同一个环境里执行。

**Windows 命令提示符（cmd）**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install .
python -m scpathaudit.cli --version
```

如果使用 PowerShell，又不想激活环境，可将每条命令开头的 `python` 换成 `.\.venv\Scripts\python.exe`。不用修改系统的脚本执行设置。

**macOS 或 Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m scpathaudit.cli --version
```

**直接安装软件包**。如果只需要核心命令，可在仓库根目录执行下面的命令，代替上面的 `python -m pip install .`。如果只下载了 whl 文件，就把路径改成该文件在本机的位置。

```bash
python -m pip install packages/scpathaudit-0.7.1-py3-none-any.whl
python -m pip check
python -m scpathaudit.bounds
```

最后一条命令会打印两组演示结果。找到 `joint_skill`，两项应分别约为 0.9375 和 0.8750。基础安装依赖 NumPy、SciPy、threadpoolctl。无需显卡。

## 2　选择数据入口

**已有成对分数。** 参考 [paired.tsv](../examples/paired.tsv)。文件使用 UTF-8 编码，列之间是制表符。四列为供者代号 `donor`、区域 `region`、实测值 `observed` 和预测值 `predicted`。同一供者同一区域有多行时程序会先求平均，缺一侧的供者会被排除，排除名单见 `run.json`。每次只放两个区域，用同一单位表示实测和预测值。

```bash
python -m scpathaudit.cli pairs --input examples/paired.tsv --positive left --negative right --out paired02
```

`contrasts.tsv` 中的 `amplitude` 是预测差值绝对值之和除以实测差值绝对值之和。比值为 1 时，个别配对仍可能发生方向反转，或不同供者的幅度增减相互抵消。请结合 `donors.tsv` 和 `error_budget.tsv` 检查。`direction` 跳过实测差为零的项，预测恰好为零时记半分。所有实测差为零时，相对误差分母为零，相关得分没有定义。

**已有每对标本的差值和允许的改动。** 参考 [contrasts.tsv](../examples/contrasts.tsv)。它和上一段的四列表是两种输入格式。注意，前一条命令输出的 `paired02/contrasts.tsv` 是汇总指标，不能作为此处的逐对输入。每行对应一条从 `right` 指向 `left` 的比较，`d` 是实测差，`raw` 是初始预测差，`step` 是允许的有符号更新量。详见[约束和计算规则](bounds_zh.md)。

**从单细胞矩阵开始。** 先运行 `python -m scpathaudit.cli demo --out toy`，打开 `toy/input` 就能看到四个文件的准确样子。把自己的输入放在仓库外，例如上一级的 `aligned` 文件夹。

| 文件 | 含义 | 运行前检查 |
|---|---|---|
| `counts.npz` | 细胞 × 基因的原始计数 | SciPy CSR 稀疏矩阵，非负、有限、整数。不可直接放标准化后的表达量 |
| `genes.tsv` | 每一列对应一个基因 | 列名 `symbol`，基因名唯一，顺序与矩阵列一致 |
| `cells.tsv` | 每一行对应一个细胞 | 必须有 `cell`、`study`、`tissue`、`donor`、`library`，与矩阵行顺序一致 |
| `panels.tsv` | 待评价的目标基因集 | 三列 `panel`、`gene`、`weight`，正向基因填 1，反向基因填 −1，默认每个使用的方向至少覆盖两个基因 |

例如，`study` 表示来源研究，`tissue` 是组织类别，`donor` 是供者代号，`library` 是文库代号。一个文库只能属于一名供者、一项研究和一种组织。同一人跨研究出现时，要沿用同一代号。程序无法只凭不相干的编号识别同一人。测序平台没有测到的基因与实测计数为零的基因应分开处理。

若已在 Python 里准备好原始计数的稀疏矩阵 `counts`，可用下列代码存文件。其余三个表仍须按矩阵顺序提供。

```python
from scipy import sparse

matrix = sparse.csr_matrix(counts)
matrix.sum_duplicates()
matrix.sort_indices()
sparse.save_npz("counts.npz", matrix)
```

## 3　让模型在没有参与训练的样本上接受检查

```bash
python -m scpathaudit.cli audit --input toy/input --panels toy/input/panels.tsv --scope both --crossed --features 40 --dimensions 8 --neighbors 10 --out repeat
```

`study` 每次留出一项研究，`tissue` 每次留出一类组织，`both` 同时评估两种情形。训练时排除与测试集共享的供者。目标基因从模型输入和测序深度分母中移除，之后再用于打分。`--crossed` 进一步区分参考库和模型拟合的影响，要求每个研究只对应一种组织。`40/8/10` 是为小例子设置的参数。

用自己的矩阵时可以先做按研究留出的检查。下面命令使用默认的 2,000 个特征、30 个主成分、30 个近邻。小型数据集请根据每个训练折的细胞数和可用基因数调小参数。

```bash
python -m scpathaudit.cli audit --input ../aligned --panels ../aligned/panels.tsv --scope study --out ../audit01
```

建议按下列顺序读结果。

1. 看 `coverage.tsv`，确认目标基因在平台上有足够覆盖。
2. 看 `folds.tsv`、`features.tsv`，确认留出的研究、组织和训练特征与计划一致。
3. 看 `libraries.tsv` 和 `studies.tsv`。前者按文库报告，后者先按供者汇总。秩相关 `rho` 越大通常表示排序越接近，平均绝对误差 `mae` 越小表示偏差越小。常量无法计算相关时留空。
4. 看 `effects.tsv`，它在 `--crossed` 模式下生成。`run.json` 记录版本、参数和校验值。结果可能带有样本标识，请勿直接上传。

## 4　接入自己的预测结果

如果已经按相同顺序准备好实测差值和预测差值，可以直接调用两个函数。

```python
from scpathaudit import contrast_metrics, contrast_budget

observed = [4, 3, 2, 1]
predicted = [2, 4, -1, 1]
print(contrast_metrics(observed, predicted))
print(contrast_budget(observed, predicted))
```

这里的 `skill` 应为 0.4。成对差值的方向必须保持一致。多个比较反复使用同一份标本时，请保留端点信息并使用上限工具。统计推断仍需考虑同一供者的重复使用。

## 5　可选的整合算法

PCA 和单位长度 PCA 随基础包安装。运行第 2 节中的合成演示后，用下列命令比较两种流程。

```bash
python -m scpathaudit.compare --input toy/input --panels toy/input/panels.tsv --features 40 --dimensions 8 --neighbors 10 --map-k 10 --methods pca unit --out toy_maps
```

打开 `toy_maps/studies.tsv`，查看同一项研究中两种方法的表现。需要其他算法时，请在独立的环境中按需安装。每次运行请指定新的输出文件夹。

```bash
python -m pip install ".[harmony]"
python -m pip install ".[scanorama]"
python -m pip install ".[scvi]"
```

Windows 上若安装 Scanorama 时提示 `annoy` 缺少 C++ 编译器，使用 Conda 的用户可以先装预编译的依赖，再装本项目。下面是在新环境中使用的命令。

```bash
conda create -n scpath-map -c conda-forge python=3.11 python-annoy=1.17.3 pip
conda activate scpath-map
python -m pip install "numpy>=1.26,<2" ".[harmony,scanorama,test]"
```

用 `--methods pca unit harmony scanorama` 替换首页比较命令中的方法列表即可调用对应适配器。scVI 需要与本机匹配的 PyTorch 及 scvi-tools，建议另建环境。载入检查点时只使用来源可信的模型。保存模型请用新目录。

Harmony 和 Scanorama 先整合训练参考集，本项目再把未见过的查询细胞映射过去。这里评估的是整个参考映射流程，解读时要把查询映射规则一起考虑。[适配器细节](integrations.md)

## 6　用多少和做得好是否相关

```bash
python analysis/use_recovery.py --demo
```

也可使用 `--input ../methods.tsv` 代替 `--demo`。文件依次包含 `method`、`count`、`skill` 三列，每种方法一行，使用相同评价任务的得分。脚本接受 3 至 8 种方法，计数或权重须为正。它用平均秩处理并列，穷举方法标签的排列，给出 Spearman 秩相关和双侧参考 P 值。还计算按使用次数抽样相对于等概率抽样的平均得分差。检验以方法标签可交换为前提。论文篇数多不能增加这里的独立方法数。

## 7　自行验证

在完整源码根目录运行 `python -m pip install ".[test]"` 和 `python -m pytest -q -rs`。可选依赖未安装时会列出跳过原因。用 `python -m pip check` 查看依赖冲突。

| 现象 | 先检查 |
|---|---|
| 找不到 scpathaudit | 是否在同一个环境里运行了 `python -m pip install .` |
| 输出文件夹已存在 | 换一个新名字，保留原有结果 |
| 报基因或细胞数不够 | 查每折训练数据的大小，调整特征数、维度和近邻数 |
| 留出后训练集为空 | 查分组和供者编号，有无跨组重复或只有一个组 |
| 模型结果和别人不同 | 对照输入顺序、平台覆盖、拆分方式和软件版本，先用合成例子比对 |

这些工具用于评估研究中的表达差异。实际疾病分级需要单独的病理依据和验证。
