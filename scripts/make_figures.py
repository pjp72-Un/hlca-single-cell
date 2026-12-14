"""Draw the README figures from the cached results.

Run with:  uv run python -m scripts.make_figures
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from plot_style.theme import (
    INK,
    MUTED,
    PAPER,
    THEME_COLOURS,
    plot_theme,
    save_figure,
)
from scripts.run_smoking import MIN_CELLS, SITES, donor_covariates, two_groups

from hlca_sc.data import PROJECT_ROOT, load_obs, load_var
from hlca_sc.preprocess import atlas_cell_qc
from hlca_sc.pseudobulk import atlas_pseudobulk, log_cpm

FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
BENCHMARK_DIR = PROJECT_ROOT / "outputs" / "benchmark"
SMOKING_DIR = PROJECT_ROOT / "outputs" / "smoking"
ATLAS_DIR = PROJECT_ROOT / "outputs" / "atlas"
LINEAGE_COLOURS = {
    "Epithelial": "sky",
    "Immune": "orange",
    "Endothelial": "yellow",
    "Stroma": "slate",
}
# nose down to lung
SITE_COLOURS = {
    "nose": "sky",
    "respiratory airway": "orange",
    "lung parenchyma": "mineral",
}
FIGURE_SIZE = (10, 6.2)


def add_title(figure: Figure, title: str) -> None:
    figure.suptitle(title, x=0.03, y=0.96, ha="left", weight="bold", fontsize=13)


def hide_axes(axis: Axes) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def legend_marker(colour: str, label: str, marker: str = "o", size: float = 8):
    """A single marker to use as a legend entry."""
    return Line2D(
        [],
        [],
        marker=marker,
        linestyle="",
        markersize=size,
        color=THEME_COLOURS[colour],
        label=label,
    )


def plot_atlas_overview() -> None:
    """Cells per dataset by site, next to genes detected per cell."""
    table = load_obs()[["dataset", "donor_id", "tissue"]].join(atlas_cell_qc())
    by_dataset = table.groupby("dataset", observed=True)
    cells = pd.crosstab(table["dataset"], table["tissue"])
    # barh puts row 0 at the bottom, so ascending order has the biggest on top
    order = cells.sum(axis=1).sort_values().index
    cells = cells.loc[order] / 1000
    donors = by_dataset["donor_id"].nunique().loc[order]
    genes = by_dataset["n_genes"].quantile([0.1, 0.5, 0.9]).unstack().loc[order]
    positions = range(len(order))

    with plot_theme(base_size=11, grid="x", categorical_axis="y"):
        figure, (size_axis, depth_axis) = plt.subplots(
            1, 2, figsize=FIGURE_SIZE, sharey=True, width_ratios=[1.45, 1]
        )
        left = pd.Series(0.0, index=order)
        for site, colour in SITE_COLOURS.items():
            size_axis.barh(
                positions,
                cells[site],
                left=left,
                height=0.62,
                color=THEME_COLOURS[colour],
                label=site.capitalize(),
            )
            left += cells[site]
        for position, (total, count) in enumerate(zip(left, donors, strict=True)):
            size_axis.text(
                total + 2,
                position,
                f"{count} donors",
                va="center",
                color=INK,
                fontsize=9.5,
            )
        size_axis.set_yticks(positions, order)
        size_axis.set_xlim(0, 150)
        size_axis.set_xlabel("Cells (thousands)")
        size_axis.legend(
            title="Sampling site", loc="lower right", bbox_to_anchor=(1.0, 0.02)
        )

        depth_axis.hlines(
            positions, genes[0.1], genes[0.9], color=THEME_COLOURS["slate"], linewidth=2
        )
        depth_axis.plot(
            genes[0.5], positions, "o", color=THEME_COLOURS["slate"], markersize=8
        )
        depth_axis.set_xscale("log")
        depth_axis.set_xticks(
            [300, 1000, 3000, 10000], ["300", "1,000", "3,000", "10k"]
        )
        depth_axis.minorticks_off()
        depth_axis.set_xlabel(
            "Genes detected per cell\n(median, 10th to 90th percentile)"
        )

        add_title(
            figure,
            "The 14 source datasets differ in size, sampling site and sequencing depth",
        )
        figure.subplots_adjust(
            left=0.235, right=0.97, top=0.88, bottom=0.16, wspace=0.08
        )
        save_figure(figure, FIGURE_DIR / "atlas_overview.png")
        plt.close(figure)


def plot_benchmark_scores() -> None:
    """Batch mixing against cell type recall, for both sets of labels."""
    methods = json.loads((BENCHMARK_DIR / "scores.json").read_text())["methods"]
    panels = {
        "label_recall": "Scored on the atlas's final labels",
        "label_recall_original": "Scored on the source studies' own labels",
    }
    # label above or below the point, so the names don't overlap
    above = {
        "Uncorrected": False,
        "ComBat": True,
        "Harmony": False,
        "Published scANVI": True,
    }

    with plot_theme(base_size=11, grid="both"):
        figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
        for axis, (key, heading) in zip(axes, panels.items(), strict=True):
            for method, scores in methods.items():
                published = method.startswith("Published")
                x, y = scores["batch_mixing"], scores[key]
                axis.plot(
                    x,
                    y,
                    "o",
                    markersize=10,
                    color=THEME_COLOURS["slate" if published else "sky"],
                )
                axis.text(
                    x,
                    y + (0.014 if above[method] else -0.014),
                    method,
                    ha="center",
                    va="bottom" if above[method] else "top",
                    color=INK,
                )
            axis.set_title(heading, loc="left", fontsize=11, color=MUTED, pad=10)
            axis.set_xlim(0, 1)
            axis.set_ylim(0.6, 1)
            axis.set_xlabel("Batch mixing within cell type (1 = fully mixed)")
        axes[0].set_ylabel("Cell types recovered from neighbours (mean recall)")

        add_title(
            figure,
            "Harmony mixes datasets best; the published embedding's lead on\n"
            "cell types disappears when scored on independent labels",
        )
        figure.subplots_adjust(
            left=0.09, right=0.97, top=0.80, bottom=0.13, wspace=0.08
        )
        save_figure(figure, FIGURE_DIR / "benchmark_scores.png")
        plt.close(figure)


def plot_benchmark_umaps() -> None:
    """UMAP of each embedding, coloured by lineage and by 10x kit."""
    saved = np.load(BENCHMARK_DIR / "embeddings.npz")
    obs = load_obs().loc[saved["cells"]]
    methods = ["Uncorrected", "Harmony", "Published scANVI"]
    kit = obs["assay"].astype(str).str.extract(r"(\d)'")[0] + "\u2032 kit"
    rows = {
        "Lineage": (obs["ann_level_1"].astype(str), LINEAGE_COLOURS),
        "10x kit": (kit, {"3\u2032 kit": "sky", "5\u2032 kit": "orange"}),
    }
    order = np.random.default_rng(0).permutation(len(obs))

    with plot_theme(base_size=11, grid="none"):
        figure, axes = plt.subplots(2, 3, figsize=(10, 7.4))
        for row, (name, (values, colours)) in enumerate(rows.items()):
            point_colours = values.map(
                {level: THEME_COLOURS[colour] for level, colour in colours.items()}
            ).to_numpy()
            for column, method in enumerate(methods):
                axis = axes[row, column]
                layout = saved[f"umap {method}"]
                axis.scatter(
                    layout[order, 0],
                    layout[order, 1],
                    c=point_colours[order],
                    s=0.6,
                    linewidths=0,
                    rasterized=True,
                )
                hide_axes(axis)
                if row == 0:
                    axis.set_title(method, fontsize=11, color=INK, pad=6)
            handles = [
                legend_marker(colour, level) for level, colour in colours.items()
            ]
            axes[row, 2].legend(
                handles=handles,
                title=name,
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
            )

        add_title(
            figure,
            "Before correction, cells separate by 10x kit as well as by lineage",
        )
        figure.subplots_adjust(
            left=0.02, right=0.84, top=0.86, bottom=0.03, wspace=0.04, hspace=0.06
        )
        save_figure(figure, FIGURE_DIR / "benchmark_umaps.png")
        plt.close(figure)


def plot_atlas_rebuild() -> None:
    """UMAP of the rebuilt atlas, and marker-based names vs published groups."""
    cells = pd.read_parquet(ATLAS_DIR / "cells.parquet")
    published = load_obs()["ann_level_2"].astype(str)
    counts = pd.crosstab(published.to_numpy(), cells["level_2"].to_numpy())
    # biggest published group first, columns in the same order
    rows = counts.sum(axis=1).sort_values(ascending=False).index
    columns = [name for name in rows if name in counts.columns]
    shares = counts.loc[rows, columns].div(counts.loc[rows].sum(axis=1), axis=0)
    ramp = LinearSegmentedColormap.from_list(
        "paper_to_blue", [PAPER, THEME_COLOURS["sky"], "#1F3D5C"]
    )
    order = np.random.default_rng(0).permutation(len(cells))[:200_000]

    with plot_theme(base_size=10.5, grid="none"):
        figure, (map_axis, grid_axis) = plt.subplots(
            1, 2, figsize=(11.5, 6.4), width_ratios=[1, 1.05]
        )
        map_axis.scatter(
            cells["umap_1"].to_numpy()[order],
            cells["umap_2"].to_numpy()[order],
            c=cells["lineage"]
            .map(LINEAGE_COLOURS)
            .map(THEME_COLOURS)
            .to_numpy()[order],
            s=0.5,
            linewidths=0,
            rasterized=True,
        )
        hide_axes(map_axis)
        handles = [
            legend_marker(colour, lineage)
            for lineage, colour in LINEAGE_COLOURS.items()
        ]
        map_axis.legend(
            handles=handles,
            title="Lineage, from marker genes",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncols=4,
            columnspacing=1.0,
            handletextpad=0.2,
        )
        map_axis.set_title(
            "Rebuilt atlas (200,000 of 584,944 cells shown)",
            loc="left",
            fontsize=10.5,
            color=MUTED,
        )

        grid_axis.imshow(shares.to_numpy(), cmap=ramp, vmin=0, vmax=1, aspect="auto")
        for row, name in enumerate(rows):
            for column in range(len(columns)):
                share = shares.iloc[row, column]
                if share >= 0.005:
                    grid_axis.text(
                        column,
                        row,
                        f"{share:.0%}",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color=PAPER if share > 0.55 else INK,
                    )
            grid_axis.text(
                len(columns) - 0.35,
                row,
                f"{counts.loc[name].sum():,}",
                ha="left",
                va="center",
                fontsize=8.5,
                color=MUTED,
            )
        grid_axis.text(
            len(columns) - 0.35, -0.75, "Cells", ha="left", fontsize=8.5, color=MUTED
        )
        grid_axis.set_xticks(range(len(columns)), columns, rotation=40, ha="right")
        grid_axis.set_yticks(range(len(rows)), rows)
        grid_axis.tick_params(colors=INK)
        grid_axis.set_xlabel("Group named from marker genes")
        grid_axis.set_ylabel("Published group")
        for spine in grid_axis.spines.values():
            spine.set_visible(False)
        grid_axis.set_title(
            "Share of each published group",
            loc="left",
            fontsize=10.5,
            color=MUTED,
        )

        add_title(
            figure,
            "Clusters named from marker genes alone match the published groups "
            "for 97% of cells",
        )
        figure.subplots_adjust(
            left=0.02, right=0.93, top=0.86, bottom=0.27, wspace=0.52
        )
        save_figure(figure, FIGURE_DIR / "atlas_rebuild.png")
        plt.close(figure)


def plot_smoking_control(gene: str = "CYP1B1") -> None:
    """One gene per donor in airway basal and secretory cells."""
    groups, sums = atlas_pseudobulk()
    symbols = load_var()["feature_name"].astype(str).to_numpy()
    column = int(np.flatnonzero(symbols == gene)[0])
    with_donor = groups.join(donor_covariates(), on="donor_id")
    kits = {
        "Seibold_2020_10Xv2": ("o", "10x 3\u2032 v2"),
        "Seibold_2020_10Xv3": ("s", "10x 3\u2032 v3"),
    }
    colours = {"never": "slate", "active": "orange"}
    rng = np.random.default_rng(0)

    with plot_theme(base_size=11, categorical_axis="x"):
        figure, axes = plt.subplots(1, 2, figsize=(8.4, 5.6), sharey=True)
        for axis, cell_type in zip(axes, ("Basal", "Secretory"), strict=True):
            samples = two_groups(
                with_donor[
                    (with_donor["tissue"] == SITES["airway"])
                    & (with_donor["ann_level_3"] == cell_type)
                    & (with_donor["n_cells"] >= MIN_CELLS)
                ],
                "smoking",
                ["never", "active"],
            )
            values = log_cpm(sums[samples.index.to_numpy()])[:, column]
            for position, level in enumerate(colours):
                of_level = (samples["smoking"] == level).to_numpy()
                axis.hlines(
                    np.median(values[of_level]),
                    position - 0.28,
                    position + 0.28,
                    color=INK,
                    linewidth=1.5,
                    zorder=2,
                )
                for dataset, (marker, _) in kits.items():
                    chosen = of_level & (samples["dataset"] == dataset).to_numpy()
                    axis.plot(
                        position + rng.uniform(-0.16, 0.16, chosen.sum()),
                        values[chosen],
                        marker,
                        markersize=9,
                        color=THEME_COLOURS[colours[level]],
                        zorder=3,
                    )
            axis.set_xticks([0, 1], ["Never smoked", "Active smoker"])
            axis.set_xlim(-0.6, 1.6)
            axis.set_title(f"{cell_type} cells", loc="left", fontsize=11, color=MUTED)
        axes[0].set_ylabel(f"{gene} expression per donor (log2 counts per million)")
        handles = [
            legend_marker("cactus", label, marker, size=9)
            for marker, label in kits.values()
        ]
        handles.append(Line2D([], [], color=INK, linewidth=1.5, label="Group median"))
        axes[1].legend(handles=handles, title="Seibold 2020 dataset", loc="lower right")

        add_title(
            figure, f"{gene} is about 20-fold higher in active smokers' airway cells"
        )
        figure.subplots_adjust(
            left=0.10, right=0.97, top=0.84, bottom=0.09, wspace=0.08
        )
        save_figure(figure, FIGURE_DIR / "smoking_cyp1b1.png")
        plt.close(figure)


def plot_smoking_overview() -> None:
    """Share of genes with p < 0.05 per cell type, against the 5% from chance."""
    summary = json.loads((SMOKING_DIR / "summary.json").read_text())
    rows = [
        {
            "site": site,
            "cell_type": cell_type,
            "share": result["share_p_below_0.05"],
            "never": result["donors"]["never"],
            "active": result["donors"]["active"],
            "significant": result["up"] + result["down"],
            "held_out_p": result["held_out"]["p_value"],
        }
        for site, results in summary["expression"].items()
        for cell_type, result in results.items()
    ]
    # airway on top (y counts up from the bottom)
    table = pd.DataFrame(rows).sort_values(
        ["site", "share"], ascending=[False, True], ignore_index=True
    )
    columns = {
        "Donors\n(never vs active)": 0.105,
        "Genes at\n5% FDR": 0.125,
        "Signature\ntest p": 0.145,
    }

    with plot_theme(base_size=11, grid="x", categorical_axis="y"):
        figure, axis = plt.subplots(figsize=(10, 7.2))
        axis.axvline(0.05, color=INK, linewidth=1.2, linestyle="--", zorder=1)
        for site, colour in SITE_COLOURS.items():
            of_site = table[table["site"].map(SITES) == site]
            if of_site.empty:
                continue
            axis.plot(
                of_site["share"],
                of_site.index,
                "o",
                markersize=9,
                color=THEME_COLOURS[colour],
                label=site.capitalize(),
                zorder=3,
            )
        for position, row in table.iterrows():
            values = (
                f"{row['never']} vs {row['active']}",
                f"{row['significant']}",
                f"{row['held_out_p']:.2f}",
            )
            for x, value in zip(columns.values(), values, strict=True):
                axis.text(x, position, value, ha="center", va="center", fontsize=9.5)
        top = len(table) - 0.2
        for name, x in columns.items():
            axis.text(x, top, name, ha="center", va="bottom", fontsize=9.5, color=MUTED)
        axis.text(
            0.051,
            top,
            "Expected by chance",
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=MUTED,
        )

        axis.set_yticks(table.index, table["cell_type"])
        axis.set_ylim(-0.7, len(table) + 0.9)
        axis.set_xlim(0, 0.156)
        axis.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
        axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.set_xlabel("Genes with p < 0.05, active vs never smokers")
        axis.xaxis.set_label_coords(0.29, -0.07)
        axis.legend(title="Sampling site", loc="lower left", bbox_to_anchor=(0.36, 0.0))

        add_title(
            figure,
            "Smoking leaves no reproducible gene signature in any cell type here",
        )
        figure.subplots_adjust(left=0.22, right=0.97, top=0.89, bottom=0.11)
        save_figure(figure, FIGURE_DIR / "smoking_overview.png")
        plt.close(figure)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_atlas_overview()
    plot_benchmark_scores()
    plot_benchmark_umaps()
    plot_atlas_rebuild()
    plot_smoking_control()
    plot_smoking_overview()
    print(f"saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
