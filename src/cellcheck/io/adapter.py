"""Conservative AnnData alignment and validation for perturbation experiments."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

CONTROL_ALIASES = {
    "ctrl", "control", "non-targeting", "nontargeting", "nt", "unperturbed",
    "negative_control", "neg_ctrl", "non_targeting", "non-targeting control",
}
PERT_COLUMNS = ("condition", "perturbation", "gene", "target_gene", "guide_identity", "pert_id")
SYMBOL_COLUMNS = ("gene_symbols", "gene_name", "symbol", "feature_name")


@dataclass
class AlignedPair:
    true: ad.AnnData
    pred: ad.AnnData
    perturbation_key: str
    control_label: str = "ctrl"
    context_key: str | None = None
    warnings: list[str] = field(default_factory=list)
    gene_coverage: float = 1.0


def _is_control(value: Any) -> bool:
    return str(value).strip().lower() in CONTROL_ALIASES


def normalize_condition(value: Any, control_label: str, underscore_separator: bool = False) -> str:
    """Canonicalize control aliases and explicit single/combinatorial targets.

    Underscores are ambiguous in identifiers and are only split when requested.
    """
    raw = str(value).strip()
    if raw.lower() == control_label.strip().lower() or _is_control(raw):
        return "ctrl"
    raw = re.sub(r"^ENSG\d+(?:\.\d+)?_", "", raw, flags=re.IGNORECASE)
    separators = r"[+;]" if not underscore_separator else r"[+;_]"
    genes = [token.strip() for token in re.split(separators, raw) if token.strip()]
    genes = [gene for gene in genes if not _is_control(gene)]
    if not genes:
        return "ctrl"
    genes = sorted(set(genes), key=str.casefold)
    return f"{genes[0]}+ctrl" if len(genes) == 1 else "+".join(genes)


def _resolve_column(adata: ad.AnnData, requested: str | None, candidates: tuple[str, ...], role: str) -> str:
    if requested:
        if requested not in adata.obs:
            raise ValueError(f"{role} column {requested!r} is not present in adata.obs.")
        return requested
    for column in candidates:
        if column in adata.obs:
            return column
    raise ValueError(f"Could not infer {role} column. Available columns: {list(adata.obs.columns)}")


def _resolve_control(series: pd.Series, requested: str | None, role: str, *, required: bool = True) -> str:
    values = series.dropna().astype(str).unique().tolist()
    if requested is not None:
        if requested not in values and not any(_is_control(v) for v in values):
            raise ValueError(f"Control label {requested!r} is missing from the {role} dataset.")
        return requested if requested in values else next(v for v in values if _is_control(v))
    matches = [value for value in values if _is_control(value)]
    if matches:
        return matches[0]
    if not required:
        return requested or "ctrl"
    raise ValueError(f"Could not infer a control label in the {role} dataset; pass control_label explicitly.")


def _map_symbol_names(adata: ad.AnnData) -> tuple[ad.AnnData, bool]:
    names = pd.Index(adata.var_names.astype(str))
    is_ensembl = bool(len(names)) and sum(n.upper().startswith("ENSG") for n in names) / len(names) >= 0.8
    if not is_ensembl:
        return adata, False
    column = next((name for name in SYMBOL_COLUMNS if name in adata.var), None)
    if column is None:
        return adata, False
    symbols = pd.Index(adata.var[column].astype(str).str.strip())
    if (symbols == "").any() or symbols.has_duplicates:
        raise ValueError(f"Cannot map Ensembl IDs through var[{column!r}]: symbols are blank or duplicated.")
    adata.var_names = symbols
    return adata, True


def _validate_matrix(adata: ad.AnnData, label: str, notices: list[str]) -> None:
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError(f"{label} AnnData must contain at least one cell and one gene.")
    if not adata.var_names.is_unique:
        raise ValueError(f"{label} var_names contain duplicates; resolve them before evaluation.")
    values = adata.X.data if sparse.issparse(adata.X) else np.asarray(adata.X).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} expression matrix contains NaN or infinite values.")
    if values.size and float(np.min(values)) < 0:
        notices.append(f"{label} matrix contains negative values; confirm the metric scale is appropriate.")
    if sparse.issparse(adata.X) and not sparse.isspmatrix_csr(adata.X):
        adata.X = adata.X.tocsr()


def _matrix_max(adata: ad.AnnData) -> float:
    if sparse.issparse(adata.X):
        return float(adata.X.max()) if adata.X.nnz else 0.0
    return float(np.max(adata.X))


def adapt_pair(
    adata_true: ad.AnnData,
    adata_pred: ad.AnnData,
    *,
    perturbation_key: str | None = None,
    control_label: str | None = None,
    context_key: str | None = None,
    underscore_separator: bool = False,
    min_gene_coverage: float = 0.5,
) -> AlignedPair:
    """Copy, validate, normalize labels, and align both AnnData objects by gene ID."""
    if not 0 < min_gene_coverage <= 1:
        raise ValueError("min_gene_coverage must be in (0, 1].")
    true, pred = adata_true.copy(), adata_pred.copy()
    notices: list[str] = []

    if context_key is not None and (context_key not in true.obs or context_key not in pred.obs):
        raise ValueError(f"Context column {context_key!r} must exist in both datasets.")
    true, mapped_true = _map_symbol_names(true)
    pred, mapped_pred = _map_symbol_names(pred)
    if mapped_true or mapped_pred:
        notices.append("Mapped Ensembl feature IDs to gene symbols using AnnData.var metadata.")
    if not true.var_names.is_unique:
        raise ValueError("True var_names contain duplicates; resolve them before evaluation.")
    if not pred.var_names.is_unique:
        raise ValueError("Prediction var_names contain duplicates; resolve them before evaluation.")

    true_key = _resolve_column(true, perturbation_key, PERT_COLUMNS, "perturbation")
    pred_key = _resolve_column(pred, perturbation_key, PERT_COLUMNS, "prediction perturbation")
    true_ctrl = _resolve_control(true.obs[true_key], control_label, "true")
    pred_ctrl = _resolve_control(pred.obs[pred_key], control_label, "prediction", required=False)
    true.obs["cellcheck_condition"] = [normalize_condition(v, true_ctrl, underscore_separator) for v in true.obs[true_key]]
    pred.obs["cellcheck_condition"] = [normalize_condition(v, pred_ctrl, underscore_separator) for v in pred.obs[pred_key]]

    true_genes, pred_genes = pd.Index(true.var_names.astype(str)), pd.Index(pred.var_names.astype(str))
    common = true_genes[true_genes.isin(pred_genes)]
    coverage = len(common) / max(1, len(true_genes))
    if len(common) == 0:
        raise ValueError("The true and prediction datasets have no matching gene identifiers.")
    if coverage < min_gene_coverage:
        raise ValueError(f"Only {coverage:.1%} of true genes match, below min_gene_coverage={min_gene_coverage:.1%}.")
    if len(common) != len(true_genes) or len(common) != len(pred_genes):
        notices.append(f"Aligned {len(common)} shared genes (true: {len(true_genes)}, prediction: {len(pred_genes)}).")
    true, pred = true[:, common].copy(), pred[:, common].copy()

    _validate_matrix(true, "True", notices)
    _validate_matrix(pred, "Prediction", notices)
    max_true, max_pred = _matrix_max(true), _matrix_max(pred)
    if (max_true > 50 and max_pred < 20) or (max_pred > 50 and max_true < 20):
        notices.append(
            f"Possible scale mismatch (max true={max_true:.3g}, prediction={max_pred:.3g}); "
            "CellCheck does not normalize or transform expression values."
        )
    if not (true.obs["cellcheck_condition"] == "ctrl").any():
        raise ValueError("The true dataset has no control cells after condition normalization.")
    if context_key and (true.obs[context_key].isna().any() or pred.obs[context_key].isna().any()):
        raise ValueError(f"Context column {context_key!r} contains missing values.")

    for notice in notices:
        warnings.warn(notice, UserWarning, stacklevel=2)
    return AlignedPair(true, pred, "cellcheck_condition", "ctrl", context_key, notices, coverage)

