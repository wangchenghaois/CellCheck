"""Create a deterministic synthetic benchmark and evaluate it end to end."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from cellcheck.engine import evaluate, write_report


def run_demo(out_dir: str | Path) -> Path:
    rng = np.random.default_rng(41)
    genes = [f"G{i:03d}" for i in range(80)]
    conditions = ["ctrl"] * 60 + ["KO_A"] * 60 + ["KO_B"] * 60
    baseline = rng.normal(4, 1, size=(1, len(genes)))
    effect = np.zeros((3, len(genes)))
    effect[0, [2, 8, 12, 25]] = [-1.8, 1.4, -1.2, 1.0]
    effect[1, [4, 10, 19, 31]] = [-1.4, 1.7, 1.1, -1.0]
    arrays = []
    for ci in range(3):
        n = 60
        mu = baseline + effect[ci]
        arrays.append(np.maximum(0, rng.normal(mu, 0.45, size=(n, len(genes)))))
    true_x = np.vstack(arrays)
    pred_x = np.vstack([arrays[0], np.maximum(0, rng.normal(baseline + effect[0] * 0.85, 0.5, (60, len(genes)))), np.maximum(0, rng.normal(baseline + effect[1] * 0.8, 0.5, (60, len(genes))))])
    obs = pd.DataFrame({"condition": conditions}, index=[f"cell{i}" for i in range(len(conditions))])
    true = ad.AnnData(X=true_x.astype("float32"), obs=obs.copy(), var=pd.DataFrame(index=genes))
    pred = ad.AnnData(X=pred_x.astype("float32"), obs=obs.copy(), var=pd.DataFrame(index=genes))
    metrics, alerts, summary = evaluate(true, pred)
    return write_report(metrics, alerts, summary, out_dir)
