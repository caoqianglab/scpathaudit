# Comparing frozen references

This release adds explicit training and query roles for integration backends. Choose a backend using the biology and assay of the intended application. No universal ranking is implied.

## Installation

The core installation includes PCA and unit-normalized PCA. Install optional integrations from a local source checkout in suitable environments.

```shell
python -m pip install ".[harmony,scanorama,test]"
python -m pip install ".[scvi,test]"
```

Separate environments may be needed when compiled dependencies differ. For scVI, install a compatible PyTorch build and use a supported Python interpreter. The validation here used Windows and Python 3.11. NumPy, SciPy, scikit-learn and multithreaded kernels can change near-tie behavior. Use trusted packages and pin your environment. Third-party licenses apply independently.

```shell
scpathaudit demo --out toy
scpathaudit-compare --input toy/input --panels toy/input/panels.tsv --features 40 --dimensions 8 --neighbors 10 --held-out S0 --methods pca unit --out mini
scpathaudit-compare --input aligned --panels panels.tsv --scope study --methods pca unit harmony scanorama --save-arrays --out mapped
scpathaudit-compare --input aligned --panels panels.tsv --scope tissue --methods scvi --threads 2 --out latent
```

The standard command uses 2,000 selected features and 30 dimensions. Real data need enough variable genes and enough cells per training study. The Python API lets you change the number of Harmony clusters, Scanorama matches and scVI training budget. The console command is also accessible via `python -m scpathaudit.compare`.

## Statistical contract

1. The caller supplies harmonized count features, prespecified panels, unique libraries, study, tissue and donor identifiers. Define the common measured assay before examining outcomes. Every query donor is purged from training. Cross-study sharing of a donor requires the same identifier in both places.
2. Reserve the union of targets before computing per-cell library sizes or selecting features. Fit feature selection and PCA on training rows. Internal scoring computes row-local panel values, but each fit receives only training predictors and training batch IDs. The only panel scores available to the neighbor readout are training responses.
3. The unadjusted PC and unit-PC baselines define the inputs of the two map adapters. Harmony runs harmonypy 0.0.10 on the original training PCs. Scanorama 1.7.4 uses the assembly stage on unit-length training PCs with exact neighbors. This replaces the usual dimensionality reduction of its full workflow. For a query, calculate its k nearest training points in the original space, then add their mean correction vector to its original coordinates. This extension is a separate local displacement adapter. Do not label results as native Harmony or native Scanorama query mapping. Compare the corresponding baseline and vary the displacement width independently of the final readout.
4. scVI uses raw counts of the same training-selected features. Its training study label conditions the decoder. The normal encoder ignores this label. The adapter uses posterior means in evaluation mode and fingerprints parameters and buffers. No query row is registered for model fitting. The default 20 epochs and 8 warm-up epochs constitute a compute budget. Evaluate convergence separately. Training changes framework random states and thread settings, so use a dedicated process. Training inputs must be counts. Keep model checkpoints and identifiers private.
5. Use the same Euclidean reference readout across representations. In optional arrays, train and query indices address the original input, train_z and query_z are aligned to those indices, and neighbors are global training row indices. The projection_hash fingerprints the PCA, not the optional integrator. run.json records configuration, versions and result digests. A complete cell representation is retained only if --save-arrays is enabled.

## Independent ordinal validation

`ordinal_by_donor(donor, grade, score)` averages repeats within each person and grade before computing a pairwise concordance and a least-squares slope. The result has one row per person. A single level cannot give an ordinal endpoint. Concordance omits equal-grade comparisons and gives half credit to equal scores. Use `concordance(grade, score)` across unrelated participants when each contributes a single score. These statistics assume higher scores indicate more severe disease. Predefine orientation. The slope scale assumes meaningful grade spacing. Report rank agreement separately.

`graph_diagnostics(batch, original, corrected)` expects two local-index matrices with distinct entries, no self-matches for training queries, and the same training row order. Use the training batch vector only. The function returns equal-weight inverse Simpson diversity, its normalization (diversity minus one divided by batch count minus one), and the overlap fraction. Uniform neighborhoods are a transparent comparator. They are not the published weighted iLISI calculation. Study mixing may be inappropriate when patients, platforms, tissues or disease are confounded.

Selection and evaluation should use separate studies. Do not train against the final grade or change a ranking rule after seeing held-out performance. A monotone rescaling preserves ranks yet can change contrast skill. This is a property of the estimands, not proof of improved clinical utility.

## Software references

* [Harmony](https://doi.org/10.1038/s41592-019-0619-0) and the [harmonypy implementation](https://github.com/slowkow/harmonypy).
* [Scanorama](https://doi.org/10.1038/s41587-019-0113-3) and its [Python implementation](https://github.com/brianhie/scanorama).
* [scVI](https://doi.org/10.1038/s41592-018-0229-2) and the [scvi-tools reference](https://docs.scvi-tools.org/).

