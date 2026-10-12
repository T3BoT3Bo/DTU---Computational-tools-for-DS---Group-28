# Movie Recommender – Group 28

Final project for DTU course 02807 *Computational Tools for Data Science*: a movie recommendation
system built on the MovieLens ml-32m ratings and IMDb metadata.

## Repository structure

```
├── MovieRecommender.ipynb   # all the code, run top to bottom
├── environment.yml          # conda environment with pinned package versions
├── data/
│   ├── processed/           # final clean tables (Parquet) used for modelling
│   └── interim/             # checkpoints created by the notebook (not in git)
└── README.md
```

`MovieRecommender.ipynb` is organised in parts:
1. **Data preparation** – cleaning MovieLens and IMDb data and joining them.

## How to run

1. **Create the environment** (recommended, so you get the same package versions):
   ```bash
   conda env create -f environment.yml
   conda activate movie-recommender
   ```
   Then open `MovieRecommender.ipynb` in Jupyter and select the kernel *Python (movie-recommender)*.
   Note: the environment uses pandas 3; the Parquet files are best read with the same environment.
2. **Download the raw data** (not included in the repository):
   - MovieLens ml-32m: <https://grouplens.org/datasets/movielens/32m/> → unzip to get the folder `ml-32m/`.
   - IMDb non-commercial datasets: <https://datasets.imdbws.com/> → download `title.basics.tsv.gz`,
     `title.ratings.tsv.gz`, `title.crew.tsv.gz`, `name.basics.tsv.gz` (optionally `title.principals.tsv.gz`)
     and decompress them to `.tsv`.
3. **Put the raw files in one folder**, then set `DATA_DIR` in the first code cell of the notebook to that folder:
   ```
   DATA_DIR/
   ├── ml-32m/            (links.csv, movies.csv, ratings.csv, tags.csv)
   ├── title.basics.tsv
   ├── title.ratings.tsv
   ├── title.crew.tsv
   ├── name.basics.tsv
   └── title.principals.tsv  
   ```
4. Run all cells (*Run → Run All Cells*).

The raw files are large (up to 4.5 GB), so the notebook reads only the needed columns with compact
types and uses DuckDB for the biggest files. It was developed on a laptop with 8 GB of RAM.

## Data sources and versions

| Source | Version / download date | Licence |
|---|---|---|
| MovieLens ml-32m | released Oct 2023 (ratings 1995–Oct 2023) | research use only |
| IMDb non-commercial datasets | downloaded **2026-10-12** (files are updated daily, so later downloads may give slightly different numbers) | non-commercial use only |

Dataset
F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

IMDb data: <https://developer.imdb.com/non-commercial-datasets/> (consulted 12/10/2026)

## Data dictionary
