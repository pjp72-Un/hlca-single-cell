"""Batch correction. Each method returns a cells x components embedding."""

import anndata as ad
import harmonypy
import numpy as np
import pandas as pd
import scanpy as sc

from hlca_sc.preprocess import scaled_pca


def combat_pca(
    adata: ad.AnnData, batch_key: str = "dataset", n_pcs: int = 50
) -> np.ndarray:
    """ComBat on the log-normalised genes, then PCA."""
    dense = ad.AnnData(
        X=np.asarray(adata.X.toarray(), dtype=np.float32),
        obs=adata.obs[[batch_key]].copy(),
    )
    sc.pp.combat(dense, key=batch_key)
    return scaled_pca(dense, n_pcs)


def harmony(pcs: np.ndarray, batches: pd.Series, seed: int = 0) -> np.ndarray:
    """Harmony on an existing PCA."""
    meta = pd.DataFrame({"batch": np.asarray(batches).astype(str)})
    result = harmonypy.run_harmony(
        pcs.astype(np.float64), meta, "batch", random_state=seed, verbose=False
    )
    corrected = np.asarray(result.Z_corr)
    if corrected.shape[0] != pcs.shape[0]:
        corrected = corrected.T  # some versions return components x cells
    return corrected.astype(np.float32)
