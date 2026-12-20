"""Optional, immutable-at-inference scVI adapter for preselected raw training counts.

This module has no import-time dependency on torch or scvi-tools. Split donors,
select disjoint features on training data, and align the query to that ordered
feature list before calling it. No query rows are registered in the training
AnnData. The model requires the standard batch-agnostic normal encoder.
"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy import sparse


def _dependencies():
    try:
        import anndata
        import pandas
        import scvi
        import torch
        from scvi.model import SCVI
    except ImportError as exc:
        raise ImportError(
            "Install the optional scvi-tools dependencies to use this adapter."
        ) from exc
    return anndata, pandas, scvi, torch, SCVI


def _names(values, key):
    a = np.asarray(values, dtype=object)
    if (
        a.ndim != 1
        or not len(a)
        or any(not isinstance(s, str) or not s.strip() or s.strip() != s for s in a)
    ):
        raise ValueError(f"Expected nonempty string {key} identifiers.")
    return tuple(a)


def _counts(counts, width, *, training):
    x = sparse.csr_matrix(counts)
    if not x.has_canonical_format:
        raise ValueError("Input must be canonical CSR with unique sorted columns.")
    if not x.shape[0] or x.shape[1] != width:
        raise ValueError("Expected nonempty cells by selected genes.")
    if x.dtype.kind not in "iuf" or not np.isfinite(x.data).all():
        raise ValueError("Expected finite raw counts.")
    if np.any(x.data < 0) or np.any(x.data != np.floor(x.data)) or x.max() > 2**24:
        raise ValueError("Expected nonnegative integer counts representable in float32.")
    if training and np.any(np.asarray(x.sum(axis=1, dtype=np.float64)) <= 0):
        raise ValueError("Zero count sum in the selected training features.")
    return x.astype(np.float32, copy=False)


@dataclass(frozen=True)
class SCVIConfig:
    """Fixed CPU training budget. No scoring or model selection on the query."""

    latent: int = 30
    hidden: int = 128
    epochs: int = 20
    warmup: int = 8
    batch_size: int = 256
    seed: int = 20_261_220
    threads: int = 2
    learning_rate: float = 0.001

    def __post_init__(self):
        fields = (self.latent, self.hidden, self.epochs, self.batch_size, self.threads)
        if not all(type(i) is int and i >= 1 for i in fields):
            raise ValueError("Use positive integer dimensions, epochs, batch size and threads.")
        if type(self.warmup) is not int or not 0 <= self.warmup < self.epochs:
            raise ValueError("Warm-up must be an integer shorter than the training budget.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed is outside the supported range.")
        if self.batch_size < 2 or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Use a batch size of at least two and a positive learning rate.")


def _training_data(counts, genes, studies, excluded):
    ad, pd, _, _, _ = _dependencies()
    names = _names(genes, "gene")
    if len(set(names)) != len(names) or set(names).intersection(excluded):
        raise ValueError("Training features must be unique and disjoint from excluded targets.")
    labels = _names(studies, "study")
    x = _counts(counts, len(names), training=True)
    if len(labels) != x.shape[0] or len(labels) < 2:
        raise ValueError("Supply one training study label for each training cell.")
    idx = [f"train_{j}" for j in range(len(labels))]
    obs = pd.DataFrame({"study": pd.Categorical(labels)}, index=idx)
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=list(names)))


class FrozenSCVI:
    """Frozen posterior means on raw query cells using training batch statistics."""

    def __init__(self, model, genes):
        self._model = model
        self.genes = tuple(genes)
        module = model.module
        if module.encode_covariates or module.latent_distribution != "normal":
            raise ValueError(
                "Expected a batch-agnostic encoder and a normal latent distribution."
            )
        if not module.use_observed_lib_size or not module.log_variational:
            raise ValueError("Only the standard count encoder is supported.")
        if tuple(model.adata.var_names) != self.genes:
            raise ValueError("Training headers do not match the fitted model.")
        module.eval()
        module.requires_grad_(False)

    @property
    def history(self):
        return self._model.history

    def save(self, directory):
        """Save parameters in a new directory. Restore with the original training data."""
        self._model.save(str(directory), overwrite=False, save_anndata=False)

    @classmethod
    def restore(cls, directory, counts, genes, studies, *, excluded=()):
        """Restore a trusted local training checkpoint with the original training matrix."""
        _, _, _, _, model_type = _dependencies()
        a = _training_data(counts, genes, studies, excluded)
        m = model_type.load(str(directory), adata=a, accelerator="cpu", device=1)
        return cls(m, a.var_names)

    def fingerprint(self):
        """Hash learned tensors, registered buffers and ordered feature names."""
        h = sha256(repr(self.genes).encode("utf-8"))
        for key, value in sorted(self._model.module.state_dict().items()):
            value = value.detach().cpu().contiguous().numpy()
            h.update(repr((key, value.dtype.str, value.shape)).encode("utf-8"))
            h.update(value.tobytes())
        return h.hexdigest()

    def native_training_mean(self, indices):
        return self._model.get_latent_representation(indices=indices, give_mean=True)

    def transform(self, counts, genes, *, batch_size=256, placeholder=0):
        """Return row-aligned posterior means without adapting to query cells.

        The native inference call requires a batch index for its interface. The
        standard encoder does not condition on it because encode_covariates is
        false. A different valid training index can be supplied as a diagnostic.
        No new study category is learned or assigned to the query.
        """
        _, _, _, torch, _ = _dependencies()
        if _names(genes, "gene") != self.genes:
            raise ValueError("Query features must match ordered training features.")
        x = _counts(counts, len(self.genes), training=False)
        module = self._model.module
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid inference chunk size.")
        if type(placeholder) is not int or not 0 <= placeholder < module.n_batch:
            raise ValueError("Invalid placeholder training index.")
        if module.encode_covariates or any(m.training for m in module.modules()):
            raise RuntimeError("The encoder is not frozen in evaluation mode.")
        before = self.fingerprint()
        z = np.empty((x.shape[0], module.n_latent), dtype=np.float32)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            for j in range(0, len(z), batch_size):
                block = torch.from_numpy(x[j : j + batch_size].toarray())
                batch = torch.full((len(block), 1), placeholder, dtype=torch.long)
                result = module.inference(x=block, batch_index=batch)
                z[j : j + len(block)] = result["qz"].loc.cpu().numpy()
        if before != self.fingerprint() or not np.isfinite(z).all():
            raise RuntimeError("Nonfinite output or model state change during inference.")
        return z


def fit_scvi(counts, genes, studies, config=SCVIConfig(), *, excluded=(), workdir=None):
    """Fit a reference-only scVI model in a dedicated CPU training process.

    scvi-tools initializes process-wide random seeds and threading settings.
    Predictor selection and donor/study embargoes belong to the caller.
    """
    _, _, scvi, torch, model_type = _dependencies()
    a = _training_data(counts, genes, studies, excluded)
    scvi.settings.seed = config.seed
    scvi.settings.num_threads = config.threads
    scvi.settings.dl_num_workers = 0
    scvi.settings.dl_persistent_workers = False
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    model_type.setup_anndata(a, batch_key="study")
    model = model_type(
        a,
        n_hidden=config.hidden,
        n_latent=config.latent,
        n_layers=1,
        dropout_rate=0.1,
        dispersion="gene",
        gene_likelihood="zinb",
        use_observed_lib_size=True,
        latent_distribution="normal",
        encode_covariates=False,
        log_variational=True,
    )
    model.train(
        max_epochs=config.epochs,
        accelerator="cpu",
        devices=1,
        train_size=1.0,
        batch_size=config.batch_size,
        early_stopping=False,
        plan_kwargs={"n_epochs_kl_warmup": config.warmup, "lr": config.learning_rate},
        benchmark=False,
        deterministic=True,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(workdir) if workdir is not None else None,
        log_every_n_steps=10,
    )
    if not model.is_trained:
        raise RuntimeError("Incomplete scVI training.")
    return FrozenSCVI(model, a.var_names)
