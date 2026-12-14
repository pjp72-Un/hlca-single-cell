"""Name clusters from marker genes, without using the published labels."""

import numpy as np
import pandas as pd
from scipy import sparse

# cell type: (published level-2 group, markers)
MARKERS = {
    "Basal": ("Airway epithelium", ("KRT5", "KRT15", "TP63")),
    "Secretory": ("Airway epithelium", ("SCGB1A1", "MUC5AC", "BPIFB1")),
    "Multiciliated": ("Airway epithelium", ("FOXJ1", "CAPS", "RSPH1", "TPPP3")),
    "AT1": ("Alveolar epithelium", ("AGER", "RTKN2", "CLIC5")),
    "AT2": ("Alveolar epithelium", ("SFTPC", "SFTPA1", "NAPSA", "LAMP3")),
    "Submucosal gland": ("Submucosal Gland", ("LTF", "PRR4", "ZG16B", "MUC5B")),
    "Macrophage": ("Myeloid", ("MARCO", "MSR1", "C1QB", "APOC1")),
    "Monocyte": ("Myeloid", ("S100A8", "S100A9", "FCN1", "VCAN")),
    "Dendritic": ("Myeloid", ("CLEC10A", "CD1C", "FCER1A")),
    "Mast": ("Myeloid", ("TPSAB1", "CPA3", "KIT", "MS4A2")),
    "T": ("Lymphoid", ("CD3D", "CD3E", "TRAC", "IL7R")),
    "NK": ("Lymphoid", ("NKG7", "GNLY", "KLRD1")),
    "B": ("Lymphoid", ("MS4A1", "CD79A", "CD79B")),
    "Plasma": ("Lymphoid", ("JCHAIN", "MZB1", "XBP1")),
    "Blood endothelial": ("Blood vessels", ("PECAM1", "VWF", "CLDN5")),
    "Lymphatic endothelial": ("Lymphatic EC", ("CCL21", "PROX1", "MMRN1")),
    "Fibroblast": ("Fibroblast lineage", ("COL1A1", "COL1A2", "DCN", "LUM")),
    "Pericyte": ("Fibroblast lineage", ("PDGFRB", "HIGD1B", "COX4I2")),
    "Smooth muscle": ("Smooth muscle", ("ACTA2", "MYH11", "DES", "CNN1")),
    "Mesothelium": ("Mesothelium", ("MSLN", "UPK3B", "CALB2", "WT1")),
}

LINEAGES = {
    "Airway epithelium": "Epithelial",
    "Alveolar epithelium": "Epithelial",
    "Submucosal Gland": "Epithelial",
    "Myeloid": "Immune",
    "Lymphoid": "Immune",
    "Hematopoietic stem cells": "Immune",
    "Blood vessels": "Endothelial",
    "Lymphatic EC": "Endothelial",
    "Fibroblast lineage": "Stroma",
    "Smooth muscle": "Stroma",
    "Mesothelium": "Stroma",
}


def marker_symbols() -> list[str]:
    return [symbol for _, symbols in MARKERS.values() for symbol in symbols]


def cluster_means(
    values: sparse.csr_matrix, clusters: np.ndarray, symbols: list[str]
) -> pd.DataFrame:
    names = np.unique(clusters)
    n_cells = values.shape[0]
    positions = np.searchsorted(names, clusters)
    membership = sparse.csr_matrix(
        (np.ones(n_cells), (positions, np.arange(n_cells))),
        shape=(len(names), n_cells),
    )
    sizes = np.asarray(membership.sum(axis=1))
    means = np.asarray(membership.dot(values).todense()) / sizes
    return pd.DataFrame(means, index=names, columns=symbols)


def marker_scores(means: pd.DataFrame) -> pd.DataFrame:
    """z-score each marker across clusters and average per cell type."""
    spread = means.std(axis=0, ddof=0).replace(0, 1)
    standardised = (means - means.mean(axis=0)) / spread
    scores = {}
    for cell_type, (_, symbols) in MARKERS.items():
        present = [symbol for symbol in symbols if symbol in standardised.columns]
        if present:
            scores[cell_type] = standardised[present].mean(axis=1)
    return pd.DataFrame(scores)


def name_clusters(scores: pd.DataFrame) -> pd.DataFrame:
    """Best-scoring cell type for each cluster, with its group and lineage."""
    cell_type = scores.idxmax(axis=1)
    level_2 = cell_type.map(lambda name: MARKERS[name][0])
    return pd.DataFrame(
        {
            "cell_type": cell_type,
            "level_2": level_2,
            "lineage": level_2.map(LINEAGES),
            "score": scores.max(axis=1),
        }
    )
