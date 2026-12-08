"""High-level evaluation workflow."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import anndata as ad

from cellcheck.diagnostics import diagnose
from cellcheck.io import adapt_pair
from cellcheck.metrics import evaluate_pair, summarize_metrics
from cellcheck.reporting import render_html


def evaluate(true: ad.AnnData, pred: ad.AnnData, *, perturbation_key: str | None = None,
             control_label: str | None = None, context_key: str | None = None,
             top_k: int = 50) -> tuple[Any, list[dict[str, str]], dict[str, Any]]:
    pair = adapt_pair(true, pred, perturbation_key=perturbation_key,
                      control_label=control_label, context_key=context_key)
    metrics = evaluate_pair(pair, top_k=top_k)
    return metrics, diagnose(metrics), summarize_metrics(metrics)


def write_report(metrics: Any, alerts: list[dict[str, str]], summary: dict[str, Any], out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(directory / "metrics.csv", index=False)
    import json
    safe_summary = {key: (None if isinstance(value, float) and not math.isfinite(value) else value)
                    for key, value in summary.items()}
    (directory / "summary.json").write_text(json.dumps({"summary": safe_summary, "alerts": alerts}, indent=2, allow_nan=False), encoding="utf-8")
    return render_html(metrics, alerts, directory / "report.html")
