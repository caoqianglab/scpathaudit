# scpathaudit · 单细胞表达差异保真度评估

**Cao Qiang's Lab · caoqianglab**　｜　Python 3.10+　｜　MIT　｜　[中文操作指南](docs/guide_zh.md)　｜　[校正上限](docs/bounds_zh.md)　｜　[研究脚本](analysis/README.md)

假设同一位患者有两份软骨标本。病变区域的表达分数比对照区域高 4 分，映射到参考图谱后，模型只预测高 2 分。方向答对了，差距却缩小了一半。换一套算法以后，这种情况有没有改善？

我们课题组用 **scpathaudit** 检查单细胞数据经过参考映射后，样本之间的表达差异还保留了多少。已经有实测值和预测值的人，可以从一张小表开始。手上有单细胞计数矩阵的人，也可以自己划分训练集和验证集。

| 你手上有什么 | 可以问什么 | 从哪里开始 |
|---|---|---|
| 两个区域的实测分数和预测分数 | 差异缩小、放大还是反向了？ | [四份配对示例](examples/paired.tsv) |
| 一批标本之间的差值和可调整范围 | 每份标本只能用一个分数时，目标还能达到吗？ | [校正上限示例](examples/contrasts.tsv) |
| 单细胞计数矩阵及样本信息 | 换一个研究或一种组织后，模型还能恢复指定基因的表达吗？ | [输入格式与操作](docs/guide_zh.md) |
| 各方法的采用次数和验证得分 | 经常被用到的方法，得分也更高吗？ | [采用率分析](analysis/use_recovery.py) |

## 第一步　安装后先跑一遍

打开本页的 **Code → Download ZIP**，解压后进入能看到 `pyproject.toml` 的目录。建议用 Python 3.11 的独立环境。第一次安装需联网下载依赖，示例本身不用联网。

```bash
python -m pip install .
python -m scpathaudit.cli --version
python -m scpathaudit.cli demo --out quick
```

版本应显示 `0.7.1`。最后一条命令会生成 288 个虚拟细胞，分属 4 项研究、2 类组织和 24 个文库。打开 `quick/studies.tsv` 看各研究的结果，打开 `quick/folds.tsv` 看每轮用了哪些研究训练和验证。**同一个输出目录不能用两次**，再运行时请把 `quick` 换成新名字。

也可以直接安装[预构建的 Python 软件包](packages/scpathaudit-0.7.1-py3-none-any.whl)。只安装这个文件时，可运行内置演示和上限计算。需要示例表、配套脚本和自动化测试时，请下载完整仓库。详见[分系统安装与常见问题](docs/guide_zh.md)。

## 第二步　用 4 对标本读懂误差

```bash
python -m scpathaudit.cli pairs --input examples/paired.tsv --positive left --negative right --out paired01
```

程序先在每个供者内算“左侧减右侧”。这里的 `positive` 指减法中的第一项，与病理阳性无关。

![合成配对示例。A 的实测差为 4、预测差为 2，B 从 3 放大到 4，C 从 2 反向到负 1，D 保持为 1。总得分为 0.40。](docs/contrast.png)

先看 `paired01/donors.tsv`。A 的差异缩小了 2，B 放大了 1，D 完全吻合。C 最值得留意。它的实测差是 +2，预测差是 −1，绝对误差是 3。其中有 1 来自幅度缩小，另外 2 来自方向反转。

再看 `paired01/error_budget.tsv`。四对实测差值的绝对值加起来是 10。将误差分别除以 10，得到下表。

| 结果列 | 示例值 | 如何理解 |
|---|---:|---|
| `attenuation` | 0.30 | 预测差距缩小造成的损失 |
| `overshoot` | 0.10 | 预测差距放大造成的损失 |
| `reversal` | 0.20 | 正负方向反转带来的额外损失 |
| `skill` | **0.40** | 1 减去上述三项损失 |

这里 **S = 1 − 绝对误差之和 / 实测差值的绝对值之和**。完全吻合时 S 为 1。若所有预测差值都是 0，且实测差值并非全为 0，S 为 0。S 也可能为负。S 为 0.40 时，误差比一律预测为零小 40%。它和“40% 的人预测正确”含义不同。

在同一组实测差值上，S 和平均绝对误差给出的优劣顺序相同。把误差分开看，能进一步说明换算法后哪一部分变了。

## 第三步　判断校正目标能不能达到

```bash
python -m scpathaudit.bounds
python -m scpathaudit.bounds --input examples/contrasts.tsv
```

第一条命令演示两种安排，第二条命令从文件读取图中右侧的方案。五份标本形成六对比较。例如 A 既和 X 比，也和 Y 比，如果两次比较都要使用 A 的同一个分数，调整一对时就必须兼顾另一对。

![两种安排各有六对比较。逐对校正的最高分都为 0.9375。共享标本分数后，方案一仍为 0.9375，方案二降到 0.8750。](docs/bounds.png)

两个方案用的是同一批数值，改变的只是每种调整范围分给哪一对。逐对计算的最高得分 `pair_skill` 都是 0.9375。要求同一份标本始终使用同一个分数后，第二种方案的 `joint_skill` 降到 0.8750。

如果目标定在 0.90，第二种方案在给定范围内就达不到目标。第一种方案有机会达到，实际能否做到还要看校正规则。这个检查需要已知的实测差值，不能拿来预测新患者的疗效或分级。[查看五列输入格式、计算原理和适用条件](docs/bounds_zh.md)。

## 第四步　比较不同映射流程

先完成第一步，随后在仓库根目录运行下面这条命令。

```bash
python -m scpathaudit.compare --input quick/input --panels quick/input/panels.tsv --features 40 --dimensions 8 --neighbors 10 --map-k 10 --methods pca unit --out mini
```

这里用同一份输入比较普通主成分分析和将每个细胞的主成分向量缩放到单位长度的做法。打开 `mini/studies.tsv` 看同一研究中两种方法的表现。更换方法时，请同时固定比较对象、基因集合和评价规则。Harmony、Scanorama 和 scVI 需要[单独安装](docs/guide_zh.md)。

## 想继续了解哪些内容？

- [从自己的数据开始](docs/guide_zh.md)　怎样准备四个输入文件，怎样核对输出，遇到报错先查什么。
- [校正上限](docs/bounds_zh.md)　检查共享标本的约束，分清可达到的上限和实际模型的得分。
- [研究配套脚本](analysis/README.md)　从已有差值表核对单个任务、不同研究和两类误差下的结果。
- [方法细节](docs/methods.md)　基因遮盖、供者隔离、矩阵处理及统计单位。
- [参考映射适配器](docs/integrations.md)　不同方法接入相同评价流程时的设置。
- [自动化测试](tests)　运行 `python -m pip install ".[test]"`，再运行 `python -m pytest -q`。没有安装的可选方法会显示为跳过。

## 版本与使用范围

本公开版基于研究使用的 scpathaudit 0.7.0，版本号为 **0.7.1**。它将共享标本校正上限整理为通用入口，补齐示例、输入校验、中文说明和配套脚本。早期的 `donor_capacity` 使用另一种更新规则。需要计算这里的联合上限时，请调用 `scpathaudit.bounds`。

所有演示均使用合成数据。仓库不含患者资料、受限数据库导出或论文原始结果，演示输出用于验证软件行为。实际运行可能在输出中保留供者、文库和研究标识，请在本地保存并依照授权使用。软件供科研评估使用。表达信号能否保留和临床病理等级能否预测，需要分别验证。

由 **Cao Qiang's Lab** 维护。许可见 [MIT License](LICENSE)。报告问题时请附软件版本、执行命令和可复现的合成示例，勿粘贴真实样本信息。
