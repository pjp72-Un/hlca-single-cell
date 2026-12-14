"""Compare batch-correction methods on the 150,000-cell subset.

Run with:  uv run python -m scripts.run_benchmark
Writes scores, embeddings, UMAPs and the variable genes to outputs/benchmark/.
Saved embeddings are reused unless --refresh is given.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from hlca_sc.data import PROJECT_ROOT, benchmark_subset, load_obs
from hlca_sc.integrate import combat_pca, harmony
from hlca_sc.metrics import (
    adjusted_rand_index,
    batch_mixing,
    label_recall,
    nearest_neighbours,
    normalised_mutual_information,
)
from hlca_sc.preprocess import (
    leiden_clusters,
    log_normalise,
    neighbour_graph,
    scaled_pca,
    umap,
    variable_genes,
)

BENCHMARK_DIR = PROJECT_ROOT / "outputs" / "benchmark"
EMBEDDINGS_PATH = BENCHMARK_DIR / "embeddings.npz"
SCORES_PATH = BENCHMARK_DIR / "scores.json"
GENES_PATH = BENCHMARK_DIR / "variable_genes.txt"
BATCH = "dataset"
LABEL = "ann_level_3"
ORIGINAL_LABEL = "original_ann_level_3"
N_NEIGHBOURS = 30
RESOLUTIONS = (0.25, 0.5, 1.0, 2.0)


def label_codes(labels: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Integer codes (-1 for unlabelled cells) and the label names."""
    known = labels.astype(object).where(labels.astype(str) != "None")
    codes, names = pd.factorize(known, sort=True)
    return codes, [str(name) for name in names]


def score_embedding(
    embedding: np.ndarray, obs: pd.DataFrame, layout: np.ndarray | None
) -> tuple[dict, np.ndarray]:
    """Score one embedding. Also returns its UMAP (``layout`` if given)."""
    types, type_names = label_codes(obs[LABEL])
    original_types, _ = label_codes(obs[ORIGINAL_LABEL])
    batches = obs[BATCH].cat.codes.to_numpy()
    labelled = types >= 0

    neighbours = nearest_neighbours(embedding, N_NEIGHBOURS)
    recall = label_recall(neighbours, types)
    mixing = batch_mixing(neighbours, batches, types)

    graph = neighbour_graph(embedding)
    clusterings = []
    for resolution in RESOLUTIONS:
        clusters = leiden_clusters(graph, resolution)
        clusterings.append(
            {
                "resolution": resolution,
                "n_clusters": int(clusters.max()) + 1,
                "nmi": normalised_mutual_information(
                    clusters[labelled], types[labelled]
                ),
                "ari": adjusted_rand_index(clusters[labelled], types[labelled]),
            }
        )
    best = max(clusterings, key=lambda row: row["nmi"])

    scores = {
        "label_recall": float(np.nanmean(recall)),
        "label_recall_original": float(
            np.nanmean(label_recall(neighbours, original_types))
        ),
        "batch_mixing": float(np.nanmean(mixing)),
        "nmi": best["nmi"],
        "ari": best["ari"],
        "clusterings": clusterings,
        "label_recall_by_type": dict(zip(type_names, recall.tolist(), strict=True)),
        "batch_mixing_by_type": dict(zip(type_names, mixing.tolist(), strict=True)),
    }
    return scores, umap(graph) if layout is None else layout


def build_embeddings() -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Run every method. Returns the embeddings, cell names and timings."""
    seconds = {}

    def timed(name: str, start: float) -> None:
        seconds[name] = round(time.perf_counter() - start, 1)
        print(f"{name}: {seconds[name]} s", flush=True)

    start = time.perf_counter()
    subset = benchmark_subset()
    log_normalise(subset)
    chosen = subset[:, variable_genes(subset)].copy()
    del subset
    GENES_PATH.write_text("\n".join(chosen.var_names))
    timed("load, normalise, choose genes", start)

    embeddings = {}
    start = time.perf_counter()
    embeddings["Uncorrected"] = scaled_pca(chosen)
    timed("Uncorrected", start)
    start = time.perf_counter()
    embeddings["ComBat"] = combat_pca(chosen)
    timed("ComBat", start)
    start = time.perf_counter()
    embeddings["Harmony"] = harmony(embeddings["Uncorrected"], chosen.obs[BATCH])
    timed("Harmony", start)
    embeddings["Published scANVI"] = chosen.obsm["X_scanvi_emb"]
    return embeddings, chosen.obs_names.to_numpy(dtype=str), seconds


def saved_arrays(saved, prefix: str) -> dict[str, np.ndarray]:
    return {
        key.removeprefix(prefix): saved[key]
        for key in saved.files
        if key.startswith(prefix)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="recompute embeddings")
    args = parser.parse_args()
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    if EMBEDDINGS_PATH.exists() and not args.refresh:
        saved = np.load(EMBEDDINGS_PATH)
        cells = saved["cells"]
        embeddings = saved_arrays(saved, "embedding ")
        layouts = saved_arrays(saved, "umap ")
        seconds = json.loads(SCORES_PATH.read_text())["seconds"]
    else:
        embeddings, cells, seconds = build_embeddings()
        layouts = {}
    obs = load_obs().loc[cells]

    results = {}
    for method, embedding in embeddings.items():
        results[method], layouts[method] = score_embedding(
            embedding, obs, layouts.get(method)
        )
        summary = {
            key: round(value, 3)
            for key, value in results[method].items()
            if isinstance(value, float)
        }
        print(method, summary, flush=True)

    report = {
        "n_cells": len(cells),
        "n_genes": len(GENES_PATH.read_text().split()),
        "seconds": seconds,
        "methods": results,
    }
    SCORES_PATH.write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        EMBEDDINGS_PATH,
        cells=cells,
        **{f"umap {method}": layout for method, layout in layouts.items()},
        **{f"embedding {method}": values for method, values in embeddings.items()},
    )
    print(f"saved to {BENCHMARK_DIR}")


if __name__ == "__main__":
    main()
