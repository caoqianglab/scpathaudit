"""scpathaudit: blocked validation of gene-panel recovery."""

from .selective import SelectiveCorrection, fit_selective, movement_audit
from .capacity import donor_capacity
from .context import ContextCalibration, neighborhood_context, fit_context, pair_context
from .adapt import Adjustment, ShadowBridge, adjust_contrast, fit_shadow
from .absolute import fit_absolute, AbsoluteCalibration
from .adapters import ReferenceMap, fit_reference
from .budget import contrast_budget
from .data import Cohort, Prepared, prepare, read_panels
from .decision import Decision, fit_scale, scale_audit, select_method
from .envelope import gate_envelope
from .engine import Config, Fold, Projection, fit_projection, folds, nearest, readout
from .integration import IntegratedFold, integrated_folds
from .metrics import (
    contrast_metrics,
    factorial_effects,
    paired_contrasts,
    rank_correlation,
    score_libraries,
)
from .ordinal import concordance, graph_diagnostics, ordinal_by_donor
from .run import Evaluation, evaluate
from .scvi_adapter import FrozenSCVI, SCVIConfig, fit_scvi
from .shift import (
    ShiftGate,
    ShiftCalibration,
    fit_gate,
    fit_calibration,
    log_distance,
    proposal_features,
)
from .summary import aggregate_libraries, decompose
from .transfer import Transfer, transfer
from .transport import transport_audit

__version__ = "0.7.1"
__all__ = [
    "donor_capacity",
    "ContextCalibration",
    "neighborhood_context",
    "fit_context",
    "pair_context",
    "gate_envelope",
    "Cohort",
    "Config",
    "Evaluation",
    "Fold",
    "Prepared",
    "Projection",
    "contrast_metrics",
    "evaluate",
    "factorial_effects",
    "fit_projection",
    "folds",
    "nearest",
    "paired_contrasts",
    "prepare",
    "rank_correlation",
    "read_panels",
    "readout",
    "score_libraries",
]


__all__ += ["Transfer", "aggregate_libraries", "decompose", "transfer"]

__all__ += ["contrast_budget"]


__all__ += [
    "FrozenSCVI",
    "IntegratedFold",
    "ReferenceMap",
    "SCVIConfig",
    "concordance",
    "fit_reference",
    "fit_scvi",
    "graph_diagnostics",
    "integrated_folds",
    "ordinal_by_donor",
]

__all__ += ["Decision", "fit_scale", "scale_audit", "select_method"]

__all__ += ["transport_audit"]

__all__ += ["Adjustment", "ShadowBridge", "adjust_contrast", "fit_shadow"]

__all__ += [
    "ShiftGate",
    "ShiftCalibration",
    "fit_gate",
    "fit_calibration",
    "log_distance",
    "proposal_features",
]

__all__ += ["fit_absolute", "AbsoluteCalibration"]

__all__ += ["SelectiveCorrection", "fit_selective", "movement_audit"]
