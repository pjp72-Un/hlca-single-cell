# hlca-single-cell

Single-cell analysis of one public dataset: the core of the integrated
[Human Lung Cell Atlas](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293)
(584,944 cells from 107 healthy donors, 14 source datasets, three sites along
the respiratory tract).

## Setup

```bash
uv sync
uv run python scripts/download_data.py   # 5.9 GB, see data/README.md
uv run pytest
```

To reproduce the results:

```bash
uv run python -m scripts.run_benchmark    # batch correction on 150,000 cells
uv run python -m scripts.run_full_atlas   # rebuild and name all 584,944 cells
uv run python -m scripts.run_smoking      # donor-level smoking analysis
uv run python -m scripts.make_figures
```

## Results

### The atlas

![Cells per dataset by sampling site, and genes detected per cell](docs/figures/atlas_overview.png)

Each donor belongs to exactly one dataset, and the datasets differ in sampling
site, 10x chemistry and depth. Any comparison across datasets
therefore mixes biology with technical differences, which is what the batch
correction below has to remove.

### Batch correction

Three ways of processing a random 150,000 cells, which is then compared with the embedding
the authors published. All start from the same 2,000 variable genes and end in
a 50-dimensional embedding (30 for the published one).

![Batch mixing against cell type recall for four embeddings](docs/figures/benchmark_scores.png)

| Embedding        | Batch mixing | Cell types, final labels | Cell types, study labels | Clusters vs labels (NMI) |
| ---------------- | ------------ | ------------------------ | ------------------------ | ------------------------ |
| Uncorrected      | 0.41         | 0.89                     | 0.77                     | 0.83                     |
| ComBat           | 0.29         | 0.89                     | 0.78                     | 0.74                     |
| Harmony          | 0.70         | 0.83                     | 0.72                     | 0.81                     |
| Published scANVI | 0.54         | 0.92                     | 0.77                     | 0.91                     |

![UMAP of three embeddings, coloured by lineage and by 10x kit](docs/figures/benchmark_umaps.png)

The 5′ kits were used by two datasets that each sampled a single site, so
some of the separation by kit before correction is biological.

### Rebuilding the whole atlas

All 584,944 cells, processed with Harmony and grouped into 35 Leiden
clusters. Each cluster is named from a fixed table of textbook marker genes
(`src/hlca_sc/annotate.py`), without looking at the published labels.

![UMAP of the rebuilt atlas and its agreement with the published groups](docs/figures/atlas_rebuild.png)

### Smoking

Cells from one donor are not independent, so each donor contributes one
sample per cell type. Active smokers are compared with
never smokers inside the same source dataset, adjusting for age and sex, using
the published cell type labels. Only five datasets contain both groups, which
leaves 7 vs 7 donors in the airway and 6 to 19 a side in the lung
parenchyma. The nose has no active smokers.

**The method works.** Run with sex in place of smoking, the same code ranks
RPS4Y1, DDX3Y, UTY, EIF1AY and XIST first out of 12,054 genes in lung
macrophages, and finds 14 genes at a 5% false discovery rate.

**The best-known smoking gene is clearly raised.** CYP1B1 is more than 20-fold
higher in smokers' airway basal cells (rank 5 of 16,753 genes, p = 0.0008)
and in secretory cells (rank 18 of 12,122, p = 0.003).

![CYP1B1 per donor in airway basal and secretory cells](docs/figures/smoking_cyp1b1.png)

**Nothing survives correction for testing thousands of genes.** Across 20
cell types, two genes in one cell type pass a 5% false discovery rate, about
what 20 separate analyses would produce by chance. CYP1B1 itself has a false
discovery rate of 0.88 in basal cells: one strong gene among 16,753 is not
enough with 14 donors.

![Share of genes with p below 0.05, donors and test results per cell type](docs/figures/smoking_overview.png)

## Data licence and citation

The atlas is distributed by CZ CELLxGENE Discover under CC BY 4.0. If you use
it, cite:

Sikkema et al., "An integrated cell atlas of the lung in health and disease",
*Nature Medicine* 29, 2023. https://doi.org/10.1038/s41591-023-02327-2
