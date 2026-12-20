# Using scpathaudit with your own data

[Project overview](../README.md) · [中文指南](guide_zh.md) · [Correction bounds](bounds_en.md) · [Companion analyses](../analysis/README.md)

Choose the analysis that matches your data. With regional scores, you can measure how well predictions preserve differences within donors. With specimen contrasts and proposed adjustments, you can calculate the highest attainable score. With raw counts, you can evaluate how well a reference map recovers gene panel scores in a held-out study or tissue.

## 1. Set up the environment

Extract the repository into a dedicated directory. Open a terminal in the directory containing `pyproject.toml`. The commands below assume Python 3.11. Use the same environment throughout each analysis and choose a new directory for every `--out` argument.

**Windows Command Prompt**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install .
python -m scpathaudit.cli --version
```

In PowerShell, create the environment with the first command. You can then replace `python` at the start of each command with `.\.venv\Scripts\python.exe`. This works without activation or changes to the script execution policy.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m scpathaudit.cli --version
```

**Install the prebuilt wheel**

For the core commands, you can replace the source installation step with the wheel installation below. If you downloaded the wheel separately, substitute its local path. The examples, companion scripts and test suite are in the full repository.

```bash
python -m pip install packages/scpathaudit-0.7.1-py3-none-any.whl
python -m pip check
python -m scpathaudit.bounds
```

The last command runs two synthetic examples. The expected `joint_skill` values are 0.9375 for `row` and 0.8750 for `diagonal`. The core package uses NumPy, SciPy and threadpoolctl and runs on a CPU.

## 2. Prepare the inputs

Use UTF-8 encoding and tab separators for all TSV files. Keep data and results containing sample identifiers outside the public repository.

### Paired regional scores

Use [paired.tsv](../examples/paired.tsv) as a template. Supply a donor identifier (`donor`), a region label (`region`), a measured score (`observed`) and a prediction in the same units (`predicted`). Include exactly two regions. The command below averages repeated measurements within each donor and region, then subtracts the right score from the left score. The `incomplete` field in `run.json` lists donors excluded because one region was missing.

```bash
python -m scpathaudit.cli pairs --input examples/paired.tsv --positive left --negative right --out paired02
```

Inspect `paired02/donors.tsv` for individual differences and `paired02/error_budget.tsv` for the contributions of attenuation, overshoot and sign reversal. The example gives `skill` = 0.40.

In `paired02/contrasts.tsv`, `amplitude` divides the sum of the absolute predicted differences by the sum of the absolute observed differences. A value of 1 can hide compensating changes in magnitude across donors or a reversal of direction. The `direction` score excludes zero observed differences and gives half credit to a zero prediction. If every observed difference is zero, the relative scores are undefined. The mean absolute error remains available.

### Specimen contrasts with proposed adjustments

Use the five columns in [examples/contrasts.tsv](../examples/contrasts.tsv). Each row compares two specimens, `left` minus `right`. Supply the observed difference `d`, the initial prediction `raw` and a signed increment `step`. The endpoints of the allowed interval are `raw` and `raw + step`.

```bash
python -m scpathaudit.bounds --input examples/contrasts.tsv
```

The file above contains individual comparisons. The similarly named `paired02/contrasts.tsv` contains aggregate metrics and cannot serve as input to this command. See [Correction bounds](bounds_en.md) for the constraints and a worked example.

### Single-cell counts

Run the demonstration once to generate four example input files under `toy/input`. The demonstration contains 288 synthetic cells from 24 libraries, four studies and two tissues.

```bash
python -m scpathaudit.cli demo --out toy
```

Prepare your own files in a separate directory such as `../aligned`.

| File | Contents | Checks |
|---|---|---|
| `counts.npz` | Raw counts with cells in rows and genes in columns | Use a SciPy CSR matrix of finite, nonnegative integer counts. Supply counts before normalization. |
| `genes.tsv` | One gene per matrix column | Use unique identifiers in `symbol` and preserve the column order. |
| `cells.tsv` | One cell per matrix row | Include `cell`, `study`, `tissue`, `donor` and `library`. Use unique cell identifiers and preserve the row order. |
| `panels.tsv` | Genes contributing to each target score | Supply `panel`, `gene` and `weight`. Use 1 for positive and −1 for negative contributions. By default, each sign represented in a panel requires at least two assayed genes. |

Each library must belong to a single donor, study and tissue. Use a consistent donor identifier across studies so the program can exclude all cells from a held-out donor. Distinguish genes the platform did not assay from measured genes with zero counts. Each cell needs a positive total count after removal of all target genes.

To save a raw count matrix named `counts` in Python, run the following code in the input directory. Provide the three metadata tables alongside the matrix.

```python
from scipy import sparse

matrix = sparse.csr_matrix(counts)
matrix.sum_duplicates()
matrix.sort_indices()
sparse.save_npz("counts.npz", matrix)
```

## 3. Evaluate held-out studies and tissues

To repeat the demonstration on the files generated in Section 2, run the following command from the repository root.

```bash
python -m scpathaudit.cli audit --input toy/input --panels toy/input/panels.tsv --scope both --crossed --features 40 --dimensions 8 --neighbors 10 --out repeat
```

The `study` setting holds out one study at a time. The `tissue` setting holds out one tissue at a time. The `both` setting runs both analyses. Every fold excludes all cells from test donors during training. The program removes the union of panel genes from the predictor matrix and the denominator used to normalize counts. It uses measured panel expression to score predictions.

The `--crossed` option requires `--scope both` and a single tissue per study. It varies the cells used to fit the projection and the cells available for reference lookup separately. The two mixed settings help interpret changes in recovery. Use the `tissue` rows for strict tissue holdout results. See [Methods](methods.md) for the design and estimands.

For a study-level evaluation of your data, start with the following command.

```bash
python -m scpathaudit.cli audit --input ../aligned --panels ../aligned/panels.tsv --scope study --out ../audit01
```

The defaults are 2,000 features, 30 principal components and 30 neighbors. The small demonstration uses 40, 8 and 10, respectively. Choose settings that the smallest training and reference sets can support.

Read the outputs in this order.

1. Check `coverage.tsv` for missing genes in each panel and each sign.
2. Inspect `folds.tsv` and `features.tsv` to verify the held-out groups, training studies and selected genes.
3. Read `libraries.tsv` for library-level metrics. In `studies.tsv`, the program averages libraries within donors and then gives each evaluable donor equal weight. Higher Spearman correlation (`rho`) indicates closer agreement in rank. Lower mean absolute error (`mae`) indicates closer agreement in score. Undefined correlations, including those for constant scores, appear as blank cells. Check the number of contributing donors and libraries for each metric.
4. For crossed analyses, inspect `effects.tsv` for the contributions of projection fitting and reference selection. Use `run.json` to verify versions, parameters and checksums.

## 4. Evaluate predictions from another model

Pass observed and predicted differences in the same donor order, using the same subtraction direction for every pair.

```python
from scpathaudit import contrast_metrics, contrast_budget

observed = [4, 3, 2, 1]
predicted = [2, 4, -1, 1]
print(contrast_metrics(observed, predicted))
print(contrast_budget(observed, predicted))
```

The total absolute error is 6 and the total observed magnitude is 10. The resulting `skill` is 1 − 6/10 = 0.40. When several comparisons share a specimen, retain both specimen identifiers for the [joint bound](bounds_en.md). Account for repeated observations from the same donor when estimating uncertainty.

## 5. Compare reference maps

The core installation includes principal component analysis (PCA) and PCA with each cell's coordinate vector scaled to unit length. To compare them on the demonstration data, run the following command.

```bash
python -m scpathaudit.compare --input toy/input --panels toy/input/panels.tsv --features 40 --dimensions 8 --neighbors 10 --map-k 10 --methods pca unit --out toy_maps
```

The comparison uses a common nearest-neighbor prediction rule. Inspect `toy_maps/studies.tsv` to compare methods on the same study and panel. To add other methods, install the relevant optional dependencies from the repository root in a suitable environment.

```bash
python -m pip install ".[harmony]"
python -m pip install ".[scanorama]"
python -m pip install ".[scvi]"
```

On Windows, if `annoy` requires a C++ compiler during Scanorama installation, Conda users can install a prebuilt dependency in a fresh environment.

```bash
conda create -n scpath-map -c conda-forge python=3.11 python-annoy=1.17.3 pip
conda activate scpath-map
python -m pip install "numpy>=1.26,<2" ".[harmony,scanorama,test]"
```

After installing both adapters, change the method list to `--methods pca unit harmony scanorama` and choose a new output directory. Harmony and Scanorama integrate the training reference. The adapters then map unseen cells using corrections estimated from nearby reference cells. Interpret scores as the performance of the complete mapping procedure.

For scVI, use a separate environment with compatible versions of PyTorch and scvi-tools. Select `--methods scvi`. Load checkpoints from trusted sources and save models to new directories. See [Integration adapters](integrations.md) for the mapping rules and training settings.

## 6. Compare method use with recovery

```bash
python analysis/use_recovery.py --demo
```

For your own data, replace `--demo` with `--input ../methods.tsv`. Provide exactly three columns in this order, `method`, `count` and `skill`. Use one row per method and scores from the same evaluation task. The script accepts three to eight distinct methods, positive counts or weights and finite scores. Both numeric columns must vary.

The script assigns average ranks to ties and enumerates all permutations of method labels. It reports Spearman correlation and a two-sided permutation P value. The `advantage` field gives the count-weighted mean skill minus the equally weighted mean. The permutation analysis assumes exchangeable method labels. The number of methods determines the number of comparison units, regardless of how many articles reported each method.

## 7. Verify the installation

Run the test suite from the root of the complete source tree.

```bash
python -m pip install ".[test]"
python -m pytest -q -rs
python -m pip check
```

The test report lists skipped tests and their reasons, including missing optional dependencies. The final command checks installed dependencies.

| Symptom | First check |
|---|---|
| Python cannot import `scpathaudit` | Run `python -m pip install .` with the interpreter you will use for the analysis. |
| The output directory already exists | Choose a new directory to preserve previous results. |
| Too few genes or cells are available | Check each training fold. Reduce the feature, component or neighbor count as appropriate. |
| A training set is empty after donor exclusion | Verify donor identifiers across groups and confirm that at least two groups are available. |
| Results differ between installations | Compare the synthetic examples first, then check input order, assay coverage, holdout groups and software versions. |

These analyses measure recovery of expression differences. Clinical grading requires independent pathological assessment and validation.
