"""Load and open the Human Lung Cell Atlas (HLCA)"""

import os
from collections.abc import Iterator
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("HLCA_ROOT", PROJECT_ROOT / "data" / "hlca"))
CACHE_DIR = PROJECT_ROOT / "outputs" / "cache"

H5AD_URL = (
    "https://datasets.cellxgene.cziscience.com/"
    "688185ad-11c2-4172-a53a-f4f1f4076860.h5ad"
)
H5AD_BYTES = 5_873_612_847
H5AD_PATH = DATA_ROOT / "hlca_core.h5ad"

CHUNK_CELLS = 50_000


def atlas_path() -> Path:
    """Path to the downloaded h5ad, with a hint if it is missing."""
    if not H5AD_PATH.is_file():
        raise FileNotFoundError(
            f"{H5AD_PATH} not found. Run `uv run python scripts/download_data.py`."
        )
    return H5AD_PATH


def open_atlas() -> ad.AnnData:
    """Open the atlas in backed mode (matrices stay on disk)."""
    return ad.read_h5ad(atlas_path(), backed="r")


def load_obs() -> pd.DataFrame:
    """Cell metadata only."""
    with h5py.File(atlas_path(), "r") as file:
        return ad.io.read_elem(file["obs"])


def load_var() -> pd.DataFrame:
    """Gene table only."""
    with h5py.File(atlas_path(), "r") as file:
        return ad.io.read_elem(file["var"])


def iter_counts(
    chunk_cells: int = CHUNK_CELLS,
) -> Iterator[tuple[int, sparse.csr_matrix]]:
    """Yield (start row, raw counts) one chunk of cells at a time."""
    with h5py.File(atlas_path(), "r") as file:
        counts = ad.io.sparse_dataset(file["raw/X"])
        n_cells = counts.shape[0]
        for start in range(0, n_cells, chunk_cells):
            yield start, counts[start : min(start + chunk_cells, n_cells)]


def load_counts(
    rows: np.ndarray | None = None, genes: np.ndarray | None = None
) -> ad.AnnData:
    """Raw counts for the given cells and genes (integer positions)."""
    if rows is not None and np.any(np.diff(rows) <= 0):
        raise ValueError("rows must be sorted and unique")

    cells = slice(None) if rows is None else rows
    blocks = []
    with h5py.File(atlas_path(), "r") as file:
        counts = ad.io.sparse_dataset(file["raw/X"])
        n_cells = counts.shape[0]
        for start in range(0, n_cells, CHUNK_CELLS):
            stop = min(start + CHUNK_CELLS, n_cells)
            if rows is None:
                block = counts[start:stop]
            else:
                first, last = np.searchsorted(rows, [start, stop])
                if first == last:
                    continue  # nothing wanted from this chunk
                block = counts[start:stop][rows[first:last] - start]
            blocks.append(block if genes is None else block[:, genes])
        obsm = {key: file["obsm"][key][:][cells] for key in file["obsm"]}

    obs = load_obs().iloc[cells]
    var = load_var() if genes is None else load_var().iloc[genes]
    return ad.AnnData(
        X=sparse.vstack(blocks, format="csr"), obs=obs, var=var, obsm=obsm
    )


def benchmark_subset(n_cells: int = 150_000, seed: int = 0) -> ad.AnnData:
    """Raw counts for a fixed random subset of cells, cached on disk."""
    cache_path = CACHE_DIR / f"subset_{n_cells}_seed{seed}.h5ad"
    if cache_path.exists():
        return ad.read_h5ad(cache_path)

    n_total = load_obs().shape[0]
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n_total, size=n_cells, replace=False))
    subset = load_counts(rows=rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    subset.write_h5ad(cache_path, compression="lzf")
    return subset
