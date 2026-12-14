# Data

Nothing in this folder is committed except this file. The project uses the
core of the integrated
[Human Lung Cell Atlas](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293)
(HLCA), distributed by CZ CELLxGENE Discover under CC BY 4.0: 584,944 cells
from 107 healthy donors, pooled from 14 source datasets, sampled from the nose,
the airways and the lung parenchyma.

## Download (5.9 GB)

```bash
uv run python scripts/download_data.py
```

This saves `data/hlca/hlca_core.h5ad`. An interrupted download resumes when the
command is run again. To keep the file elsewhere, set the `HLCA_ROOT`
environment variable to the folder that contains `hlca_core.h5ad`.

The script fetches one pinned version of the dataset
(`688185ad-11c2-4172-a53a-f4f1f4076860`, CELLxGENE schema 7.1.0). The dataset's
permanent id on CELLxGENE is `066943a2-fdac-4b29-b348-40cede398e4e`.

## Layout

One AnnData file, 584,944 cells (rows) by 27,402 genes (columns):

```
hlca_core.h5ad
├── X          # normalised, log-transformed expression (sparse)
├── raw.X      # raw counts (sparse)
├── obs        # one row per cell, 67 columns
├── var        # one row per gene; index is the Ensembl id, symbol in feature_name
├── obsm       # X_scanvi_emb (30-d integrated embedding), X_umap
└── obsp       # neighbour graph: connectivities, distances
```

Useful `obs` columns:

| Column                                 | Meaning                                         |
| -------------------------------------- | ----------------------------------------------- |
| `ann_level_1` … `ann_level_5`          | Cell type labels, coarse (4) to fine            |
| `ann_finest_level`                     | Finest label available for each cell (61 types) |
| `cell_type`                            | Cell Ontology label (50 types)                  |
| `donor_id`, `sample`                   | 107 donors, 166 samples                         |
| `dataset`, `study`                     | 14 source datasets from 11 studies              |
| `assay`                                | 10x chemistry (5 kinds)                         |
| `tissue`, `tissue_level_2`             | Sampling site                                   |
| `sex`, `age_or_mean_of_age_range`, `BMI`, `smoking_status` | Donor covariates            |

Each matrix holds 1.14 billion non-zero values, about 14 GB in memory as
stored, so the two do not fit in 31 GB of RAM together. `open_atlas()` leaves
them on disk.

## Citation

Sikkema et al., "An integrated cell atlas of the lung in health and disease",
*Nature Medicine* 29, 2023. https://doi.org/10.1038/s41591-023-02327-2
