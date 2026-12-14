"""Shared test data."""

from collections.abc import Callable

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def make_toy_counts(n_cells: int = 300, n_genes: int = 60, seed: int = 0) -> ad.AnnData:
    """Three cell types in two batches; the first 20 genes carry a batch shift."""
    rng = np.random.default_rng(seed)
    types = rng.integers(0, 3, size=n_cells)
    batches = rng.integers(0, 2, size=n_cells)
    rates = rng.gamma(2.0, 1.0, size=(3, n_genes))[types]
    rates[:, :20] *= 1 + 2 * batches[:, None]
    obs = pd.DataFrame(
        {"cell_type": types, "dataset": pd.Categorical(batches.astype(str))},
        index=[f"cell{i}" for i in range(n_cells)],
    )
    counts = sparse.csr_matrix(rng.poisson(rates).astype(np.float32))
    return ad.AnnData(X=counts, obs=obs)


@pytest.fixture
def toy_counts() -> Callable[..., ad.AnnData]:
    """The builder itself, so tests can pick the size and seed."""
    return make_toy_counts
