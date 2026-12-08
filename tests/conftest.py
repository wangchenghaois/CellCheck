import anndata as ad
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_pair():
    genes = [f"g{i}" for i in range(12)]
    obs = pd.DataFrame({"condition": ["NT"] * 10 + ["KO_A"] * 10},
                       index=[f"c{i}" for i in range(20)])
    rng = np.random.default_rng(5)
    base = rng.normal(3, 0.3, (10, 12))
    changed = base + np.array([1.0, -0.8, 0.6] + [0.0] * 9)
    true = ad.AnnData(X=np.vstack([base, changed]).astype("float32"), obs=obs.copy(),
                      var=pd.DataFrame(index=genes))
    pred = ad.AnnData(X=np.vstack([base, changed])[:, ::-1].astype("float32"), obs=obs.copy(),
                      var=pd.DataFrame(index=genes[::-1]))
    pred = pred[:, genes].copy()
    return true, pred
