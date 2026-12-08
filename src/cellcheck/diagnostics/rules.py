"""Small, explicit diagnostic rules; alerts are prompts for investigation."""

from __future__ import annotations

import pandas as pd


def diagnose(metrics: pd.DataFrame) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    rel = pd.to_numeric(metrics["relative_rmse_vs_control"], errors="coerce")
    pearson = pd.to_numeric(metrics["pearson_delta"], errors="coerce")
    direction = pd.to_numeric(metrics["direction_accuracy"], errors="coerce")
    if rel.notna().any() and (rel >= 1.0).mean() >= 0.5:
        alerts.append({"level": "warning", "code": "CONTROL_BASELINE", "message": "At least half of evaluated conditions do not beat the zero-effect control-mean baseline by RMSE."})
    if pearson.notna().any() and (pearson < 0).mean() >= 0.25:
        alerts.append({"level": "warning", "code": "DIRECTION_REVERSAL", "message": "At least one quarter of conditions have negative delta-expression correlation; inspect reversed or misaligned effects."})
    if direction.notna().any() and direction.median() < 0.6:
        alerts.append({"level": "warning", "code": "LOW_DIRECTION_ACCURACY", "message": "Median gene-wise effect direction accuracy is below 60%."})
    if metrics["n_true_cells"].min() < 5 or metrics["n_pred_cells"].min() < 5:
        alerts.append({"level": "info", "code": "SMALL_GROUPS", "message": "Some condition groups contain fewer than five cells; summary means may be unstable."})
    if not alerts:
        alerts.append({"level": "info", "code": "NO_RULE_TRIGGERED", "message": "No configured alert rule was triggered. This is not evidence of biological validity."})
    return alerts
