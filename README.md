# CellCheck

**Transparent diagnostics for virtual-cell perturbation predictions.**

CellCheck compares measured and predicted single-cell perturbation responses. Its first release focuses on a reproducible pipeline:

1. validate and align AnnData inputs by gene ID;
2. canonicalize control and perturbation labels;
3. calculate pseudobulk delta-expression metrics against an explicit no-change baseline;
4. surface descriptive failure patterns by context and perturbation;
5. render a self-contained HTML report.

CellCheck is an early research utility. It does not establish biological validity, infer causal mechanisms, or replace experimental validation. The diagnostics are descriptive and scale-dependent.

## Install

Python 3.10–3.12 is supported.

```bash
python -m pip install cellcheck-virtual-cell
```

For development:

```bash
python -m pip install -e '.[dev]'
```

## Quick start

```bash
cellcheck demo --out-dir ./cellcheck-demo
```

This generates a deterministic in-memory synthetic benchmark, runs the same evaluation workflow used for real data, and writes `report.html` plus CSV/JSON summaries.

To evaluate your own AnnData files:

```bash
cellcheck run \
  --true-data data/observed.h5ad \
  --pred-data data/predicted.h5ad \
  --pert-col condition \
  --ctrl-label ctrl \
  --context-col cell_type \
  --output-dir reports/model-a
```

`--context-col` is optional. Both files need an expression matrix in `.X`, a perturbation label in `.obs`, and gene identifiers in `.var_names`. Prediction and observed gene names are aligned by exact identifiers; when available, Ensembl IDs can be mapped through `.var['gene_symbols']` (or another recognized symbol column). CellCheck does not normalize expression values or silently rename duplicate genes.

To compare multiple prediction files, repeat `--model NAME=PATH`:

```bash
cellcheck compare \
  --true-data data/observed.h5ad \
  --model ModelA=predictions/model_a.h5ad \
  --model ModelB=predictions/model_b.h5ad \
  --output-dir reports/comparison
```

This writes an individual report per model and a combined `comparison.csv`.

## Python API

```python
import anndata as ad
from cellcheck import evaluate

metrics, alerts, summary = evaluate(
    ad.read_h5ad("observed.h5ad"),
    ad.read_h5ad("predicted.h5ad"),
    perturbation_key="condition",
    control_label="ctrl",
    context_key="cell_type",
)
print(summary)
print(alerts)
```

## What the metrics mean

- `pearson_delta` and `spearman_delta`: correlation between observed and predicted pseudobulk delta vectors across genes. Constant vectors return `NaN` because correlation is undefined.
- `rmse_delta`: gene-wise RMSE on delta expression.
- `control_baseline_rmse`: error from predicting zero effect (the matched control mean). It is evaluated against held-out outcomes, so use it as a benchmark, not as a training input.
- `relative_rmse_vs_control`: predicted RMSE divided by the zero-effect baseline RMSE; values below 1 beat this baseline.
- `top_effect_overlap`: overlap of the top absolute observed and predicted effects. This is **not** significance-based DEG recall.
- `direction_accuracy`: fraction of genes with matching signs of observed and predicted delta.

The automatic alerts use documented heuristics; thresholds are not universal biological cutoffs. Always inspect per-perturbation values, experimental replicates, normalization, and train/test splits.

## Input conventions

- `.obs` should include a perturbation column. Common names such as `condition`, `perturbation`, `gene`, and `target_gene` can be inferred, or set `--perturbation-key` explicitly.
- Control aliases such as `ctrl`, `control`, `NT`, and `non-targeting` are mapped to `ctrl`. Set `--control-label` when inference is ambiguous.
- Single targets are normalized to `GENE+ctrl`; explicit combinations separated by `+` or `;` are sorted. Underscore splitting is opt-in because underscores may be part of identifiers.
- Delta metrics are centered on the measured control mean in the matching context. A prediction file does not need its own control cells.
- Possible raw-count/log-scale mismatches are warned about, not transformed automatically.

## Development and validation

```bash
python -m pytest
ruff check src tests
python -m build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow and [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

MIT. See [LICENSE](LICENSE).

