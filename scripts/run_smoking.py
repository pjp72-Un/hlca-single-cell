"""Smoking: cell type abundance and expression, one sample per donor.

Run with:  uv run python -m scripts.run_smoking
Writes a table per test and summary.json to outputs/smoking/.

Active vs never smokers within each source dataset, adjusted for age and sex.
Former smokers are left out.
"""

import json

import numpy as np
import pandas as pd

from hlca_sc.data import PROJECT_ROOT, load_obs, load_var
from hlca_sc.pseudobulk import (
    atlas_pseudobulk,
    centred_log_ratio,
    expressed_genes,
    log_cpm,
)
from hlca_sc.stats import (
    compare_groups,
    held_out_test,
    informative_blocks,
    term_design,
)

SMOKING_DIR = PROJECT_ROOT / "outputs" / "smoking"
SITES = {"airway": "respiratory airway", "parenchyma": "lung parenchyma"}
MIN_CELLS = 20  # cells of a type for a donor to count for that type
MIN_SITE_CELLS = 200  # cells at a site for a donor to be in the abundance test
MIN_DONORS = 5  # per group
N_PERMUTATIONS = 2000
N_HELD_OUT_PERMUTATIONS = 500
SIGNATURE_SIZE = 50  # genes up and down in the held-out signature
FDR = 0.05
POSITIVE_CONTROLS = ("CYP1B1", "CYP1A1", "AHRR", "ALDH3A1", "NQO1")
SEX_CONTROLS = ("XIST", "RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY")


def donor_covariates() -> pd.DataFrame:
    """Dataset, smoking status, age and sex per donor."""
    obs = load_obs()
    donors = obs.groupby("donor_id", observed=True).agg(
        dataset=("dataset", "first"),
        smoking=("smoking_status", "first"),
        age=("age_or_mean_of_age_range", "first"),
        sex=("sex", "first"),
    )
    donors.index = donors.index.astype(str)
    return donors.astype({"dataset": str, "smoking": str, "sex": str})


def two_groups(samples: pd.DataFrame, term: str, levels: list[str]) -> pd.DataFrame:
    """Samples in one of the two ``levels``, from datasets that have both."""
    kept = samples[samples[term].isin(levels) & samples["age"].notna()].copy()
    kept[term] = pd.Categorical(kept[term], categories=levels)
    return informative_blocks(kept, term, "dataset")


def enough_donors(samples: pd.DataFrame, term: str) -> bool:
    return len(samples) > 0 and samples[term].value_counts().min() >= MIN_DONORS


def adjustments(samples: pd.DataFrame, term: str) -> list[str]:
    """Age and sex, or just age if sex is confounded with dataset."""
    others = [name for name in ("age", "sex") if name != term]
    design, _ = term_design(samples, term, others, "dataset")
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return ["age"]
    return others


def describe(samples: pd.DataFrame, term: str) -> dict:
    return {
        "donors": samples[term].value_counts().to_dict(),
        "datasets": samples.groupby("dataset")[term].value_counts().unstack().to_dict(),
    }


def expression_test(
    sums: np.ndarray, samples: pd.DataFrame, term: str, genes: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Test every expressed gene. ``samples`` is indexed by row of ``sums``.

    Returns the gene table sorted by p-value and the held-out signature test.
    """
    counts = sums[samples.index.to_numpy()]
    keep = expressed_genes(counts, min_samples=samples[term].value_counts().min())
    values = log_cpm(counts)[:, keep]
    covariates = adjustments(samples, term)

    table = compare_groups(values, samples, term, covariates, "dataset", N_PERMUTATIONS)
    table.insert(0, "symbol", genes["feature_name"].astype(str).to_numpy()[keep])
    table.insert(0, "gene", genes.index.to_numpy()[keep])

    design, column = term_design(samples, term, covariates, "dataset")
    t, p_value, _ = held_out_test(
        values,
        design,
        column,
        samples["dataset"].to_numpy(),
        SIGNATURE_SIZE,
        N_HELD_OUT_PERMUTATIONS,
    )
    return table.sort_values("p_value").reset_index(drop=True), {
        "t": round(t, 3),
        "p_value": round(p_value, 4),
    }


def summarise(table: pd.DataFrame, controls: tuple[str, ...]) -> dict:
    """Number of significant genes, and where the control genes landed."""
    significant = table["fdr"] < FDR
    found = table[table["symbol"].isin(controls)].copy()
    found["rank"] = found.index + 1
    columns = ["rank", "effect", "t", "p_value", "fdr", "p_permutation"]
    return {
        "genes_tested": len(table),
        "up": int((significant & (table["effect"] > 0)).sum()),
        "down": int((significant & (table["effect"] < 0)).sum()),
        "share_p_below_0.05": round(float((table["p_value"] < 0.05).mean()), 4),
        "share_permutation_p_below_0.05": round(
            float((table["p_permutation"] < 0.05).mean()), 4
        ),
        "top_genes": table["symbol"].head(10).tolist(),
        "controls": found.set_index("symbol")[columns].round(5).to_dict("index"),
        "controls_not_tested": [
            symbol for symbol in controls if symbol not in set(found["symbol"])
        ],
    }


def abundance_test(groups: pd.DataFrame, donors: pd.DataFrame, site: str):
    """Test cell type proportions at ``site`` against smoking (CLR)."""
    at_site = groups[(groups["tissue"] == site) & (groups["ann_level_3"] != "None")]
    cells = at_site.pivot_table(
        index="donor_id", columns="ann_level_3", values="n_cells", fill_value=0
    )
    cells = cells[cells.sum(axis=1) >= MIN_SITE_CELLS]
    samples = two_groups(cells.join(donors), "smoking", ["never", "active"])
    if not enough_donors(samples, "smoking"):
        return None, samples
    counts = samples[cells.columns]
    # keep cell types with 10+ cells in at least half the donors
    common = counts.columns[(counts >= 10).mean(axis=0) >= 0.5]
    table = compare_groups(
        centred_log_ratio(counts[common].to_numpy()),
        samples,
        "smoking",
        adjustments(samples, "smoking"),
        "dataset",
        N_PERMUTATIONS,
    )
    table.insert(0, "cell_type", common)
    share = counts[common].div(counts.sum(axis=1), axis=0)
    for level in ("never", "active"):
        table[f"mean_share_{level}"] = (
            share[samples["smoking"] == level].mean(axis=0).to_numpy()
        )
    return table.sort_values("p_value").reset_index(drop=True), samples


def main() -> None:
    SMOKING_DIR.mkdir(parents=True, exist_ok=True)
    groups, sums = atlas_pseudobulk()
    donors, genes = donor_covariates(), load_var()
    with_donor = groups.join(donors, on="donor_id")
    summary = {"sex_check": {}, "abundance": {}, "expression": {}}

    # sanity check: the same code run on sex should find XIST and the Y genes
    macrophages = with_donor[
        (with_donor["tissue"] == SITES["parenchyma"])
        & (with_donor["ann_level_3"] == "Macrophages")
        & (with_donor["n_cells"] >= MIN_CELLS)
    ]
    by_sex = two_groups(macrophages, "sex", ["female", "male"])
    table, held_out = expression_test(sums, by_sex, "sex", genes)
    table.to_parquet(SMOKING_DIR / "sex_check_parenchyma_macrophages.parquet")
    summary["sex_check"] = {
        **describe(by_sex, "sex"),
        **summarise(table, SEX_CONTROLS),
        "held_out": held_out,
    }
    print("sex check:", json.dumps(summary["sex_check"]), flush=True)

    for name, site in SITES.items():
        table, samples = abundance_test(groups, donors, site)
        if table is not None:
            table.to_parquet(SMOKING_DIR / f"abundance_{name}.parquet")
            summary["abundance"][name] = {
                **describe(samples, "smoking"),
                "cell_types_tested": len(table),
                "significant": table.loc[
                    table["fdr_permutation"] < FDR, "cell_type"
                ].tolist(),
            }
            print(f"abundance {name}:", summary["abundance"][name], flush=True)

        summary["expression"][name] = {}
        at_site = with_donor[
            (with_donor["tissue"] == site)
            & (with_donor["ann_level_3"] != "None")
            & (with_donor["n_cells"] >= MIN_CELLS)
        ]
        for cell_type, of_type in at_site.groupby("ann_level_3"):
            samples = two_groups(of_type, "smoking", ["never", "active"])
            if not enough_donors(samples, "smoking"):
                continue
            table, held_out = expression_test(sums, samples, "smoking", genes)
            slug = cell_type.lower().replace(" ", "_")
            table.to_parquet(SMOKING_DIR / f"expression_{name}_{slug}.parquet")
            result = {
                **describe(samples, "smoking"),
                **summarise(table, POSITIVE_CONTROLS),
                "held_out": held_out,
            }
            summary["expression"][name][cell_type] = result
            print(
                f"{name} {cell_type}: {result['donors']} genes {len(table)} "
                f"up {result['up']} down {result['down']} held-out {held_out}",
                flush=True,
            )

    (SMOKING_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved to {SMOKING_DIR}")


if __name__ == "__main__":
    main()
