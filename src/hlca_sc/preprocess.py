"""Per-cell QC and the standard scanpy steps."""

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from hlca_sc.data import CACHE_DIR, iter_counts, load_obs, load_var

QC_CACHE = CACHE_DIR / "cell_qc.parquet"


def cell_qc(counts: sparse.csr_matrix, is_mito: np.ndarray) -> pd.DataFrame:
    """Total counts, genes detected and mitochondrial fraction per cell."""
    total = np.asarray(counts.sum(axis=1)).ravel()
    mito = np.asarray(counts[:, is_mito].sum(axis=1)).ravel()
    return pd.DataFrame(
        {
            "total_counts": total,
            "n_genes": np.diff(counts.indptr),
            "mito_fraction": np.divide(
                mito, total, out=np.zeros_like(mito), where=total > 0
            ),
        }
    )


def atlas_cell_qc() -> pd.DataFrame:
    """``cell_qc`` for the whole atlas, cached on disk."""
    if QC_CACHE.exists():
        return pd.read_parquet(QC_CACHE)

    is_mito = load_var()["feature_name"].astype(str).str.startswith("MT-").to_numpy()
    table = pd.concat(
        [cell_qc(block, is_mito) for _, block in iter_counts()], ignore_index=True
    )
    table.index = load_obs().index
    QC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(QC_CACHE)
    return table


def log_normalise(
    adata: ad.AnnData, totals: np.ndarray | None = None, target: float = 1e4
) -> None:
    """Normalise each cell to ``target`` counts and log1p, in place.

    Pass ``totals`` (counts over all genes) when ``adata`` only has some of
    the genes loaded.
    """
    counts = sparse.csr_matrix(adata.X, dtype=np.float32)
    if totals is None:
        totals = np.asarray(counts.sum(axis=1)).ravel()
    scaled = sparse.diags(target / np.maximum(totals, 1)).dot(counts).tocsr()
    scaled.data = np.log1p(scaled.data)
    adata.X = scaled.astype(np.float32)


def variable_genes(
    adata: ad.AnnData, n_genes: int = 2000, batch_key: str | None = "dataset"
) -> np.ndarray:
    """Mask of the top variable genes, ranked within each batch."""
    table = sc.pp.highly_variable_genes(
        adata, n_top_genes=n_genes, batch_key=batch_key, flavor="seurat", inplace=False
    )
    return table["highly_variable"].to_numpy()


def scaled_pca(adata: ad.AnnData, n_pcs: int = 50, seed: int = 0) -> np.ndarray:
    """Scale each gene (clipped at 10) and return the top PCs."""
    scaled = sc.pp.scale(adata, max_value=10, copy=True)
    sc.pp.pca(scaled, n_comps=n_pcs, svd_solver="arpack", random_state=seed)
    return scaled.obsm["X_pca"].astype(np.float32)


def scaled_pca_chunked(
    adata: ad.AnnData, n_pcs: int = 50, chunk_cells: int = 50_000
) -> np.ndarray:
    values = sparse.csr_matrix(adata.X, dtype=np.float32)
    n_cells, n_genes = values.shape
    mean = np.asarray(values.mean(axis=0)).ravel()
    mean_square = np.asarray(values.multiply(values).mean(axis=0)).ravel()
    spread = np.sqrt((mean_square - mean**2) * n_cells / (n_cells - 1))
    spread[spread == 0] = 1

    def standardised(start: int) -> np.ndarray:
        block = values[start : start + chunk_cells].toarray().astype(np.float64)
        return np.clip((block - mean) / spread, -10, 10)

    total = np.zeros(n_genes)
    products = np.zeros((n_genes, n_genes))
    for start in range(0, n_cells, chunk_cells):
        block = standardised(start)
        total += block.sum(axis=0)
        products += block.T @ block
    # clipping shifts the means a little, so re-centre
    centre = total / n_cells
    covariance = (products - n_cells * np.outer(centre, centre)) / (n_cells - 1)
    _, vectors = np.linalg.eigh(covariance)
    leading = vectors[:, ::-1][:, :n_pcs]

    return np.concatenate(
        [
            ((standardised(start) - centre) @ leading).astype(np.float32)
            for start in range(0, n_cells, chunk_cells)
        ]
    )


def neighbour_graph(embedding: np.ndarray, n_neighbours: int = 15) -> ad.AnnData:
    """AnnData holding the embedding and its kNN graph."""
    holder = ad.AnnData(obsm={"X_embedding": np.asarray(embedding, dtype=np.float32)})
    sc.pp.neighbors(holder, n_neighbors=n_neighbours, use_rep="X_embedding")
    return holder


def leiden_clusters(graph: ad.AnnData, resolution: float, seed: int = 0) -> np.ndarray:
    """Leiden clusters as integer labels."""
    sc.tl.leiden(
        graph,
        resolution=resolution,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )
    return graph.obs["leiden"].astype(int).to_numpy()


def umap(graph: ad.AnnData, seed: int = 0) -> np.ndarray:
    """UMAP coordinates for a neighbour graph."""
    sc.tl.umap(graph, random_state=seed)
    return graph.obsm["X_umap"].astype(np.float32)
