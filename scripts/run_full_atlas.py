"""Rebuild the whole atlas from raw counts and name its clusters.

Run with:  uv run python -m scripts.run_full_atlas
Needs outputs/benchmark/variable_genes.txt from scripts.run_benchmark.
Writes one row per cell and a summary to outputs/atlas/.
"""

import json
import time

import numpy as np
import pandas as pd

from hlca_sc.annotate import (
    cluster_means,
    marker_scores,
    marker_symbols,
    name_clusters,
)
from hlca_sc.data import PROJECT_ROOT, load_counts, load_var
from hlca_sc.integrate import harmony
from hlca_sc.metrics import adjusted_rand_index, normalised_mutual_information
from hlca_sc.preprocess import (
    atlas_cell_qc,
    leiden_clusters,
    log_normalise,
    neighbour_graph,
    scaled_pca_chunked,
    umap,
)

ATLAS_DIR = PROJECT_ROOT / "outputs" / "atlas"
GENES_PATH = PROJECT_ROOT / "outputs" / "benchmark" / "variable_genes.txt"
RESOLUTION = 1.0


def marker_positions(var: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Column positions and symbols of the marker genes found in the atlas."""
    symbols = var["feature_name"].astype(str)
    first = ~symbols.duplicated()  # a few symbols have two Ensembl ids
    lookup = pd.Series(np.flatnonzero(first), index=symbols[first])
    found = lookup.reindex(marker_symbols()).dropna().astype(int).sort_values()
    return found.to_numpy(), found.index.tolist()


def agreement(truth: pd.Series, predicted: pd.Series) -> dict:
    """Overall accuracy, and recall for each published group."""
    correct = truth.to_numpy() == predicted.to_numpy()
    by_group = pd.Series(correct).groupby(truth.to_numpy()).mean()
    return {"accuracy": float(correct.mean()), "recall": by_group.round(4).to_dict()}


def main() -> None:
    ATLAS_DIR.mkdir(parents=True, exist_ok=True)
    seconds = {}

    def timed(name: str, start: float) -> None:
        seconds[name] = round(time.perf_counter() - start, 1)
        print(f"{name}: {seconds[name]} s", flush=True)

    var = load_var()
    totals = atlas_cell_qc()["total_counts"].to_numpy()

    start = time.perf_counter()
    variable = np.sort(var.index.get_indexer(GENES_PATH.read_text().split()))
    chosen = load_counts(genes=variable)
    obs = chosen.obs
    log_normalise(chosen, totals=totals)
    timed("load and normalise variable genes", start)

    start = time.perf_counter()
    pcs = scaled_pca_chunked(chosen)
    del chosen
    timed("PCA", start)

    start = time.perf_counter()
    corrected = harmony(pcs, obs["dataset"])
    timed("Harmony", start)

    start = time.perf_counter()
    graph = neighbour_graph(corrected)
    clusters = leiden_clusters(graph, RESOLUTION)
    timed("neighbours and clusters", start)

    start = time.perf_counter()
    layout = umap(graph)
    del graph
    timed("UMAP", start)

    start = time.perf_counter()
    positions, symbols = marker_positions(var)
    markers = load_counts(genes=positions)
    log_normalise(markers, totals=totals)
    means = cluster_means(markers.X, clusters, symbols)
    names = name_clusters(marker_scores(means))
    timed("marker annotation", start)

    cells = pd.DataFrame(
        {
            "cluster": clusters,
            "umap_1": layout[:, 0],
            "umap_2": layout[:, 1],
            "cell_type": names["cell_type"].reindex(clusters).to_numpy(),
            "level_2": names["level_2"].reindex(clusters).to_numpy(),
            "lineage": names["lineage"].reindex(clusters).to_numpy(),
        },
        index=obs.index,
    )
    cells.to_parquet(ATLAS_DIR / "cells.parquet")
    names.join(means).to_parquet(ATLAS_DIR / "clusters.parquet")
    np.save(ATLAS_DIR / "harmony_pcs.npy", corrected)

    published_level_2 = obs["ann_level_2"].astype(str)
    published_lineage = obs["ann_level_1"].astype(str)
    labelled = (obs["ann_level_3"].astype(str) != "None").to_numpy()
    level_3 = obs["ann_level_3"].astype(str).to_numpy()
    report = {
        "n_cells": len(cells),
        "n_clusters": int(clusters.max()) + 1,
        "resolution": RESOLUTION,
        "seconds": seconds,
        "lineage": agreement(published_lineage, cells["lineage"]),
        "level_2": agreement(published_level_2, cells["level_2"]),
        "clusters_vs_level_3": {
            "nmi": normalised_mutual_information(clusters[labelled], level_3[labelled]),
            "ari": adjusted_rand_index(clusters[labelled], level_3[labelled]),
        },
    }
    (ATLAS_DIR / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("lineage", "level_2")}, indent=2))
    print(f"saved to {ATLAS_DIR}")


if __name__ == "__main__":
    main()
