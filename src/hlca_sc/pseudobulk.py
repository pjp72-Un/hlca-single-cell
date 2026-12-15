"""pseudobulk: raw counts summed per donor, site and cell type.

cells from one donor aren't independent so we test on these, not single cells.
"""

import numpy as np
import pandas as pd
from scipy import sparse

from hlca_sc.data import CACHE_DIR, iter_counts, load_obs

GROUP_KEYS = ("donor_id", "tissue", "ann_level_3")


def group_cells(
    obs: pd.DataFrame, keys: tuple[str, ...]
) -> tuple[np.ndarray, pd.DataFrame]:
    """each cell's group number + a table of groups w/ cell counts."""
    grouped = obs[list(keys)].astype(str).groupby(list(keys), sort=True)
    groups = grouped.size().rename("n_cells").reset_index()
    return grouped.ngroup().to_numpy(), groups


def sum_by_group(
    counts: sparse.csr_matrix, codes: np.ndarray, n_groups: int
) -> np.ndarray:
    """sum counts per group (groups x genes)."""
    n_cells = counts.shape[0]
    membership = sparse.csr_matrix(
        (np.ones(n_cells), (codes, np.arange(n_cells))), shape=(n_groups, n_cells)
    )
    return np.asarray(membership.dot(counts).todense(), dtype=np.float64)


def atlas_pseudobulk(
    keys: tuple[str, ...] = GROUP_KEYS,
) -> tuple[pd.DataFrame, np.ndarray]:
    """group table + groups x genes sums for the whole atlas, cached."""
    name = "pseudobulk_" + "_".join(keys)
    table_path, sums_path = CACHE_DIR / f"{name}.parquet", CACHE_DIR / f"{name}.npy"
    if table_path.exists() and sums_path.exists():
        return pd.read_parquet(table_path), np.load(sums_path)

    codes, groups = group_cells(load_obs(), keys)
    sums = None
    for start, block in iter_counts():
        part = sum_by_group(block, codes[start : start + block.shape[0]], len(groups))
        sums = part if sums is None else sums + part
    sums = sums.astype(np.float32)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    groups.to_parquet(table_path)
    np.save(sums_path, sums)
    return groups, sums


def expressed_genes(
    sums: np.ndarray, min_samples: int, min_count: float = 10
) -> np.ndarray:
    """genes with min_count counts in at least min_samples samples.

    use the smaller group's size for min_samples or genes only on in that
    group get yeeted.
    """
    return (sums >= min_count).sum(axis=0) >= min_samples


def log_cpm(sums: np.ndarray) -> np.ndarray:
    """log2 CPM per sample, 0.5 pseudocount."""
    totals = sums.sum(axis=1, keepdims=True)
    return np.log2((sums + 0.5) / (totals + 1) * 1e6)


def centred_log_ratio(cell_counts: np.ndarray) -> np.ndarray:
    """CLR of a samples x cell types count table.

    proportions sum to 1 so one type going up drags the rest down, CLR fixes
    that. +0.5 so no log(0).
    """
    logs = np.log(cell_counts + 0.5)
    return logs - logs.mean(axis=1, keepdims=True)
