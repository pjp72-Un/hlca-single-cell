"""Scores for an embedding: cell types kept apart, batches mixed."""

import numpy as np
from sklearn.neighbors import NearestNeighbors


def nearest_neighbours(embedding: np.ndarray, k: int = 30) -> np.ndarray:
    """Indices of each cell's ``k`` nearest neighbours, itself excluded."""
    n_cells = embedding.shape[0]
    search = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1)
    found = search.fit(embedding).kneighbors(embedding, return_distance=False)
    # drop self; with exact duplicates a cell can be missing from its own
    # list, in which case drop the last neighbour instead
    own = found == np.arange(n_cells)[:, None]
    own[~own.any(axis=1), -1] = True
    return found[~own].reshape(n_cells, k)


def neighbour_votes(
    neighbours: np.ndarray, codes: np.ndarray, n_classes: int
) -> np.ndarray:
    """Per cell, how many neighbours have each code (-1 is ignored)."""
    n_cells = neighbours.shape[0]
    votes = np.zeros((n_cells, n_classes), dtype=np.int32)
    cells = np.arange(n_cells)
    for column in neighbours.T:
        voted = codes[column]
        known = voted >= 0
        # one entry per cell in a column, so += is safe here
        votes[cells[known], voted[known]] += 1
    return votes


def label_recall(neighbours: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per label, the share of cells whose neighbours vote for that label."""
    n_classes = int(labels.max()) + 1
    predicted = neighbour_votes(neighbours, labels, n_classes).argmax(axis=1)
    correct = predicted == labels
    recall = np.full(n_classes, np.nan)
    for label in range(n_classes):
        members = labels == label
        if members.any():
            recall[label] = correct[members].mean()
    return recall


def batch_mixing(
    neighbours: np.ndarray,
    batches: np.ndarray,
    labels: np.ndarray,
    min_same: int = 5,
    min_cells: int = 20,
) -> np.ndarray:
    """Return, per label, how well batches are mixed among its cells."""
    n_cells = neighbours.shape[0]
    n_batches = int(batches.max()) + 1
    counts = np.zeros((n_cells, n_batches), dtype=np.int32)
    for column in neighbours.T:
        same = np.flatnonzero((labels[column] == labels) & (labels >= 0))
        counts[same, batches[column[same]]] += 1
    n_same = counts.sum(axis=1)
    usable = n_same >= min_same
    shares = counts[usable] / n_same[usable, None]
    differ = np.zeros(n_cells)
    differ[usable] = 1 - (shares**2).sum(axis=1)

    n_classes = int(labels.max()) + 1
    scores = np.full(n_classes, np.nan)
    for label in range(n_classes):
        members = labels == label
        chosen = members & usable
        if chosen.sum() < min_cells:
            continue
        makeup = np.bincount(batches[members], minlength=n_batches) / members.sum()
        differ_overall = 1 - (makeup**2).sum()
        if differ_overall < 1e-9:
            continue
        # what n_same neighbours drawn at random from this label would give
        expected = differ_overall * (1 - 1 / n_same[chosen])
        scores[label] = differ[chosen].mean() / expected.mean()
    return scores


def contingency(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cross-tabulate two labellings."""
    _, first_codes = np.unique(first, return_inverse=True)
    _, second_codes = np.unique(second, return_inverse=True)
    table = np.zeros((first_codes.max() + 1, second_codes.max() + 1))
    np.add.at(table, (first_codes, second_codes), 1)
    return table


def adjusted_rand_index(first: np.ndarray, second: np.ndarray) -> float:
    """Adjusted Rand index."""

    def pairs(counts: np.ndarray) -> float:
        return float((counts * (counts - 1) / 2).sum())

    table = contingency(first, second)
    together = pairs(table)
    in_first, in_second = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = in_first * in_second / pairs(table.sum())
    best = (in_first + in_second) / 2
    if best == expected:
        return 1.0
    return (together - expected) / (best - expected)


def normalised_mutual_information(first: np.ndarray, second: np.ndarray) -> float:
    """NMI, normalised by the mean of the two entropies."""

    def entropy(shares: np.ndarray) -> float:
        shares = shares[shares > 0]
        return float(-(shares * np.log(shares)).sum())

    joint = contingency(first, second)
    joint = joint / joint.sum()
    rows, columns = joint.sum(axis=1), joint.sum(axis=0)
    mean_entropy = (entropy(rows) + entropy(columns)) / 2
    if mean_entropy == 0:
        return 1.0
    shared = entropy(rows) + entropy(columns) - entropy(joint.ravel())
    return shared / mean_entropy
