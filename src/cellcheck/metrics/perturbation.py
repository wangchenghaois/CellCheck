"""Effect-level metrics for perturbation response prediction.

CellCheck compares condition means (pseudo-bulk effects) and keeps cells as
replicates only for means and dispersion summaries. These metrics do not
replace replicate-aware statistical testing for differential expression.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

from cellcheck.io.adapter import AlignedPair


def _dense_rows(matrix: Any, rows: np.ndarray) -> np.ndarray:
    block = matrix[rows]
    return block.toarray() if sparse.issparse(block) else np.asarray(block)


def _mean(matrix: Any, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        raise ValueError("Cannot calculate a mean for an empty cell group.")
    if sparse.issparse(matrix):
        return np.asarray(matrix[mask].mean(axis=0)).ravel()
    return np.asarray(matrix[mask].mean(axis=0)).ravel()


def _corr(a: np.ndarray, b: np.ndarray, method: str = "pearson") -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    result = stats.pearsonr(a, b).statistic if method == "pearson" else stats.spearmanr(a, b).statistic
    return float(result) if np.isfinite(result) else float("nan")


def _top_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, len(a))
    if k == 0 or not np.any(a) or not np.any(b):
        return float("nan")
    a_idx = np.argpartition(np.abs(a), -k)[-k:]
    b_idx = np.argpartition(np.abs(b), -k)[-k:]
    return float(len(np.intersect1d(a_idx, b_idx)) / k)


def evaluate_pair(pair: AlignedPair, *, top_k: int = 50) -> pd.DataFrame:
    """Return one row per perturbation and context with prediction diagnostics.

    The held-out observed response is compared to the predicted response,
    both relative to the matched control mean. A control-mean predictor has
    zero response, so its error is the RMS magnitude of the true response.
    """
    if top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    true, pred = pair.true, pair.pred
    labels_true = true.obs[pair.perturbation_key].astype(str).to_numpy()
    labels_pred = pred.obs[pair.perturbation_key].astype(str).to_numpy()
    contexts = [None] if pair.context_key is None else sorted(
        set(true.obs[pair.context_key].astype(str)) & set(pred.obs[pair.context_key].astype(str))
    )
    if not contexts:
        raise ValueError("True and prediction datasets have no shared contexts.")
    true_context = np.array(["__all__"] * true.n_obs) if pair.context_key is None else true.obs[pair.context_key].astype(str).to_numpy()
    pred_context = np.array(["__all__"] * pred.n_obs) if pair.context_key is None else pred.obs[pair.context_key].astype(str).to_numpy()
    perturbations = sorted((set(labels_true) & set(labels_pred)) - {"ctrl"})
    if not perturbations:
        raise ValueError("No shared non-control perturbations found in true and prediction data.")
    rows: list[dict[str, Any]] = []
    genes = np.asarray(true.var_names.astype(str))
    for context in contexts:
        context = "__all__" if context is None else context
        true_ctrl = (labels_true == "ctrl") & (true_context == context)
        pred_ctrl = (labels_pred == "ctrl") & (pred_context == context)
        if not true_ctrl.any():
            continue
        baseline_true = _mean(true.X, true_ctrl)
        # Predictions may omit control cells; the reference control comes from true data.
        baseline_pred = _mean(pred.X, pred_ctrl) if pred_ctrl.any() else baseline_true
        for perturbation in perturbations:
            true_mask = (labels_true == perturbation) & (true_context == context)
            pred_mask = (labels_pred == perturbation) & (pred_context == context)
            if not true_mask.any() or not pred_mask.any():
                continue
            delta_true = _mean(true.X, true_mask) - baseline_true
            delta_pred = _mean(pred.X, pred_mask) - baseline_pred
            error = delta_pred - delta_true
            denom = float(np.dot(delta_true, delta_true))
            rows.append({
                "perturbation": perturbation,
                "context": context,
                "n_true_cells": int(true_mask.sum()),
                "n_pred_cells": int(pred_mask.sum()),
                "pearson_delta": _corr(delta_true, delta_pred),
                "spearman_delta": _corr(delta_true, delta_pred, "spearman"),
                "direction_accuracy": float(np.mean(np.sign(delta_true) == np.sign(delta_pred))),
                "top_effect_overlap": _top_overlap(delta_true, delta_pred, top_k),
                "rmse_delta": float(np.sqrt(np.mean(error ** 2))),
                "control_baseline_rmse": float(np.sqrt(np.mean(delta_true ** 2))),
                "relative_rmse_vs_control": float(np.sqrt(np.mean(error ** 2)) / np.sqrt(np.mean(delta_true ** 2))) if denom > 0 else float("nan"),
                "true_effect_rms": float(np.sqrt(np.mean(delta_true ** 2))),
                "n_genes": len(genes),
                "top_k": int(min(top_k, len(genes))),
            })
    if not rows:
        raise ValueError("No perturbation/context groups had both true and predicted cells.")
    return pd.DataFrame(rows)


def summarize_metrics(metrics: pd.DataFrame) -> dict[str, float | int]:
    """Aggregate per-condition metrics using the median to limit outlier impact."""
    summary: dict[str, float | int] = {"n_conditions": len(metrics)}
    for column in ("pearson_delta", "spearman_delta", "direction_accuracy", "top_effect_overlap", "rmse_delta", "relative_rmse_vs_control"):
        values = pd.to_numeric(metrics[column], errors="coerce").dropna()
        summary[column] = float(values.median()) if not values.empty else float("nan")
    return summary
