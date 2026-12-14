"""Linear models fitted to many outcomes at once, and permutation tests.

Outcomes are the columns of a samples x outcomes array (genes, or cell type
abundances). They all share one design matrix.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Fit:
    """OLS estimates for one term, one value per outcome."""

    effect: np.ndarray
    standard_error: np.ndarray
    t: np.ndarray
    p_value: np.ndarray
    degrees_of_freedom: int


def design_matrix(covariates: pd.DataFrame) -> pd.DataFrame:
    """Design matrix with an intercept.

    Numeric columns are centred. Anything else is dummy coded as
    ``column[level]``, with the first level as the baseline.
    """
    columns = {"intercept": np.ones(len(covariates))}
    for name, values in covariates.items():
        if pd.api.types.is_numeric_dtype(values) and values.dtype != bool:
            columns[name] = values.to_numpy(dtype=float) - values.mean()
            continue
        levels = pd.Categorical(values).remove_unused_categories()
        for level in levels.categories[1:]:
            columns[f"{name}[{level}]"] = (levels == level).astype(float)
    return pd.DataFrame(columns, index=covariates.index)


def fit_term(outcomes: np.ndarray, design: np.ndarray, term: int) -> Fit:
    """OLS for every column of ``outcomes`` at once; returns one term."""
    n_samples, n_terms = design.shape
    degrees_of_freedom = n_samples - n_terms
    if degrees_of_freedom < 1:
        raise ValueError(f"{n_samples} samples cannot fit {n_terms} terms")
    if np.linalg.matrix_rank(design) < n_terms:
        raise ValueError("design matrix columns are linearly dependent")

    # beta = (X'X)^-1 X'Y, var(beta_j) = sigma^2 * [(X'X)^-1]_jj
    inverse = np.linalg.inv(design.T @ design)
    coefficients = inverse @ design.T @ outcomes
    residuals = outcomes - design @ coefficients
    residual_variance = (residuals**2).sum(axis=0) / degrees_of_freedom
    standard_error = np.sqrt(residual_variance * inverse[term, term])
    effect = coefficients[term]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(standard_error > 0, effect / standard_error, 0.0)
    p_value = 2 * stats.t.sf(np.abs(t), degrees_of_freedom)
    return Fit(effect, standard_error, t, p_value, degrees_of_freedom)


def permute_within_blocks(
    values: np.ndarray, blocks: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Shuffle ``values`` within each block."""
    shuffled = values.copy()
    for block in np.unique(blocks):
        members = np.flatnonzero(blocks == block)
        shuffled[members] = values[rng.permutation(members)]
    return shuffled


def permutation_test(
    outcomes: np.ndarray,
    design: np.ndarray,
    term: int,
    blocks: np.ndarray,
    n_permutations: int = 2000,
    seed: int = 0,
) -> tuple[Fit, np.ndarray]:
    """Permutation test for one term, shuffling its column within blocks.

    Returns the observed fit and two-sided p-values (share of shuffles with
    |t| >= observed). The observed labelling counts as one shuffle, so the
    smallest possible p is 1 / (n_permutations + 1).
    """
    rng = np.random.default_rng(seed)
    observed = fit_term(outcomes, design, term)
    as_extreme = np.ones(outcomes.shape[1])
    shuffled_design = design.copy()
    for _ in range(n_permutations):
        shuffled_design[:, term] = permute_within_blocks(design[:, term], blocks, rng)
        shuffled = fit_term(outcomes, shuffled_design, term)
        as_extreme += np.abs(shuffled.t) >= np.abs(observed.t) - 1e-12
    return observed, as_extreme / (n_permutations + 1)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values. NaNs are left out and stay NaN."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    tested = np.flatnonzero(~np.isnan(p_values))
    if tested.size == 0:
        return adjusted
    order = tested[np.argsort(p_values[tested])]
    scaled = p_values[order] * tested.size / np.arange(1, tested.size + 1)
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1)
    return adjusted


def informative_blocks(samples: pd.DataFrame, term: str, block: str) -> pd.DataFrame:
    """Drop blocks where ``term`` only takes one value."""
    n_values = samples.groupby(block, observed=True)[term].transform("nunique")
    return samples[n_values > 1]


def term_design(
    samples: pd.DataFrame, term: str, covariates: list[str], block: str
) -> tuple[np.ndarray, int]:
    """Design for outcome ~ term + covariates + block, and the term's column.

    ``term`` needs exactly two levels. The effect is second minus first.
    """
    levels = pd.Categorical(samples[term]).remove_unused_categories().categories
    if len(levels) != 2:
        raise ValueError(f"{term} must have two levels, found {list(levels)}")
    design = design_matrix(samples[[term, *covariates, block]])
    return design.to_numpy(), design.columns.get_loc(f"{term}[{levels[1]}]")


def compare_groups(
    outcomes: np.ndarray,
    samples: pd.DataFrame,
    term: str,
    covariates: list[str],
    block: str,
    n_permutations: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Fit outcome ~ term + covariates + block for a two-level ``term``.

    One row per outcome: effect (second level minus first), t, p-value and
    BH FDR, plus the p-value and FDR from permuting ``term`` within ``block``.

    Permutation p-values bottom out at 1 / (n_permutations + 1), which is too
    coarse to pass FDR over thousands of genes. For genes, use them as a
    check on the t-test p-values.
    """
    design, column = term_design(samples, term, covariates, block)
    blocks = samples[block].astype(str).to_numpy()
    fit, p_permutation = permutation_test(
        outcomes, design, column, blocks, n_permutations, seed
    )
    return pd.DataFrame(
        {
            "effect": fit.effect,
            "standard_error": fit.standard_error,
            "t": fit.t,
            "p_value": fit.p_value,
            "fdr": benjamini_hochberg(fit.p_value),
            "p_permutation": p_permutation,
            "fdr_permutation": benjamini_hochberg(p_permutation),
        }
    )


def held_out_scores(
    outcomes: np.ndarray, design: np.ndarray, term: int, n_top: int = 50
) -> np.ndarray:
    """Leave-one-out signature score for each sample.

    Fit without the sample, take the ``n_top`` outcomes with the highest and
    lowest t, and score the sample as mean(top) - mean(bottom). NaN if the
    model can't be fitted without that sample.
    """
    n_samples = outcomes.shape[0]
    scores = np.full(n_samples, np.nan)
    for sample in range(n_samples):
        others = np.arange(n_samples) != sample
        try:
            t = fit_term(outcomes[others], design[others], term).t
        except ValueError:
            continue
        order = np.argsort(t)
        scores[sample] = (
            outcomes[sample, order[-n_top:]].mean()
            - outcomes[sample, order[:n_top]].mean()
        )
    return scores


def held_out_test(
    outcomes: np.ndarray,
    design: np.ndarray,
    term: int,
    blocks: np.ndarray,
    n_top: int = 50,
    n_permutations: int = 500,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Test whether the held-out scores differ along ``term``.

    Returns the t statistic for ``term`` in a model of the scores, a one-sided
    permutation p-value and the scores. Each permutation reruns everything,
    including picking the signature.
    """

    def statistic(model: np.ndarray) -> tuple[float, np.ndarray]:
        scores = held_out_scores(outcomes, model, term, n_top)
        scored = ~np.isnan(scores)
        fit = fit_term(scores[scored, None], model[scored], term)
        return float(fit.t[0]), scores

    rng = np.random.default_rng(seed)
    observed, scores = statistic(design)
    as_high = 1
    shuffled = design.copy()
    for _ in range(n_permutations):
        shuffled[:, term] = permute_within_blocks(design[:, term], blocks, rng)
        try:
            as_high += statistic(shuffled)[0] >= observed
        except ValueError:
            as_high += 1  # shuffle can't be fitted: count it as a hit
    return observed, as_high / (n_permutations + 1), scores
