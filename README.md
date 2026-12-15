# hlca-single-cell

project using single cell data from
[Human Lung Cell Atlas](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293):
584,944 cells, 107 healthy donors, 14 datasets.

## setup

```bash
uv sync
uv run python scripts/download_data.py   # 5.9 GB
uv run pytest
```

## run it

```bash
uv run python -m scripts.run_benchmark    # batch correction on 150k cells
uv run python -m scripts.run_full_atlas   # rebuild + name every cell
uv run python -m scripts.run_smoking      # smokers vs never smokers
uv run python -m scripts.make_figures
```

## results

![Cells per dataset by sampling site, and genes detected per cell](docs/figures/atlas_overview.png)

### batch correction

| Embedding        | Batch mixing | Cell types, final labels | Cell types, study labels | Clusters vs labels (NMI) |
| ---------------- | ------------ | ------------------------ | ------------------------ | ------------------------ |
| Uncorrected      | 0.41         | 0.89                     | 0.77                     | 0.83                     |
| ComBat           | 0.29         | 0.89                     | 0.78                     | 0.74                     |
| Harmony          | 0.70         | 0.83                     | 0.72                     | 0.81                     |
| Published scANVI | 0.54         | 0.92                     | 0.77                     | 0.91                     |

harmony mixes batches best, scANVI keeps cell types cleanest.

![Batch mixing against cell type recall for four embeddings](docs/figures/benchmark_scores.png)

![UMAP of three embeddings, coloured by lineage and by 10x kit](docs/figures/benchmark_umaps.png)

### whole atlas

harmony + 35 leiden clusters, named from marker genes only (no peeking at the
published labels).

![UMAP of the rebuilt atlas and its agreement with the published groups](docs/figures/atlas_rebuild.png)

### smoking

CYP1B1 is 20x+ up in smokers' airway basal cells, but with 7 v 7 donors nothing
survives FDR. sample size said no.

![CYP1B1 per donor in airway basal and secretory cells](docs/figures/smoking_cyp1b1.png)

![Share of genes with p below 0.05, donors and test results per cell type](docs/figures/smoking_overview.png)

## data

CC BY 4.0 via CZ CELLxGENE. Sikkema et al., "An integrated cell atlas of the
lung in health and disease", *Nature Medicine* 29, 2023.
https://doi.org/10.1038/s41591-023-02327-2
