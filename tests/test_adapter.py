import anndata as ad
import numpy as np
import pandas as pd
import pytest

from cellcheck.io import adapt_pair, normalize_condition


def test_control_alias_gene_alignment_and_no_pred_control(toy_pair):
    true, pred = toy_pair
    pred = pred[pred.obs["condition"] != "NT"].copy()
    pred.obs["condition"] = pred.obs["condition"].replace("KO_A", "ENSG000001_KO_A")
    pair = adapt_pair(true, pred)
    assert list(pair.true.var_names) == list(pair.pred.var_names)
    assert set(pair.true.obs.cellcheck_condition) == {"ctrl", "KO_A+ctrl"}
    assert set(pair.pred.obs.cellcheck_condition) == {"KO_A+ctrl"}
    np.testing.assert_array_equal(pair.true.X, pair.true.X.copy())


def test_combinatorial_order_and_underscore_policy():
    assert normalize_condition("B+A", "ctrl") == "A+B"
    assert normalize_condition("B_A", "ctrl") == "B_A+ctrl"
    assert normalize_condition("B_A", "ctrl", underscore_separator=True) == "A+B"


def test_duplicate_gene_names_rejected(toy_pair):
    true, pred = toy_pair
    true.var_names = ["same"] * true.n_vars
    with pytest.raises(ValueError, match="duplicates"):
        adapt_pair(true, pred)


def test_nonfinite_values_rejected(toy_pair):
    true, pred = toy_pair
    true.X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        adapt_pair(true, pred)


def test_ensembl_mapping():
    obs = pd.DataFrame({"condition": ["ctrl", "G"]})
    var = pd.DataFrame({"gene_symbols": ["A", "B"]}, index=["ENSG000001", "ENSG000002"])
    a = ad.AnnData(X=np.ones((2, 2)), obs=obs.copy(), var=var.copy())
    b = ad.AnnData(X=np.ones((2, 2)), obs=obs.copy(), var=var.copy())
    pair = adapt_pair(a, b)
    assert list(pair.true.var_names) == ["A", "B"]

