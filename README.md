# Movie Recommender – Group 28

Final project for DTU course 02807 *Computational Tools for Data Science*: a movie recommendation
system built on the MovieLens ml-32m ratings and IMDb metadata.

## Repository structure

```
├── MovieRecommender.ipynb   # Part 1 (data preparation) and Part 2 (recommenders), run top to bottom
├── recommender.py           # code of Part 2 (K-means, PCY, matrix factorization, popularity, hybrid)
├── tests/                   # unit tests for recommender.py
├── environment.yml          # conda environment with pinned package versions
└── data/
    ├── processed/           # clean tables used for modelling, included in git (see Data dictionary)
    ├── experiments/         # results of Part 2 (ranking_metrics.csv, summary.json, top10_by_algorithm.csv)
    └── interim/             # checkpoints created by the notebook (not in git)
```

## How to run

**Quick run (no download needed):** the clean data is in `data/processed/`.
```bash
conda env create -f environment.yml
conda activate movie-recommender
```
Open `MovieRecommender.ipynb`, select the kernel *Python (movie-recommender)* and run all cells.
With `RUN_DATA_PREPARATION = False` (default) the data-preparation cells are skipped and the clean tables are loaded.

**Full run (optional, about 8 GB of downloads):** rebuild the clean data from the raw files.
1. Download MovieLens ml-32m (folder `ml-32m/`, with `checksums.txt` to verify the files) and the IMDb files
   `title.basics`, `title.ratings`, `title.crew`, `name.basics`, `title.principals` (`.tsv.gz`, decompress to `.tsv`).
   All files are also compressed and uploaded on this Google Drive link (https://drive.google.com/file/d/1Rq9snvwRTviRQIPzgYMHTmBMkshRy9W8/view?usp=sharing).
2. Put them in one folder and set `DATA_DIR` in the first code cell of the notebook to that folder.
3. Set `RUN_DATA_PREPARATION = True` and run all cells (this overwrites `data/processed/`).


## Data sources

| Source | Version / download date | Licence |
|---|---|---|
| [MovieLens ml-32m](https://grouplens.org/datasets/movielens/32m/) | generated Oct 2023, released May 2024 (ratings 1995–Oct 2023) | research use only |
| IMDb non-commercial datasets | downloaded **2026-10-12** (updated daily, so later downloads give slightly different counts) | non-commercial use only |

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4): 19:1–19:19.
<https://doi.org/10.1145/2827872> · IMDb data: <https://developer.imdb.com/non-commercial-datasets/> (consulted 12/10/2026)

The clean tables are transformations of these datasets and keep their conditions (research / non-commercial use, citation required).

## Data dictionary

The data preparation produces three files in `data/processed/`:

| File | Content | Size | In git |
|---|---|---|---|
| `movies.parquet` | one row per movie (77,319 rows) | 21 MB | yes |
| `ratings/` (4 files `part-0.parquet` … `part-3.parquet`) | one row per (user, movie) rating (31,688,608 rows), split into 4 files of about 39 MB because GitHub refuses files above 100 MB; each user is entirely in one file | 157 MB | yes |
| `preprocessing_log.csv` | row counts of every preparation step (rows in/out, matches, missing values) | 3 KB | yes |

**How to load them**
```python
import pandas as pd
movies = pd.read_parquet("data/processed/movies.parquet")
ratings = pd.read_parquet("data/processed/ratings")   # reads the 4 parts as one table, about 0.6 GB in memory
```
List columns (e.g. `genres`, `cast`) come back as NumPy arrays; use `movies["genres"].map(list)` for Python lists.
To read only part of the ratings without loading everything, use DuckDB, e.g.
`duckdb.sql("SELECT * FROM 'data/processed/ratings/*.parquet' WHERE userId <= 10000").df()`.

### `movies.parquet`

Missing values: numbers and text use `<NA>` / `NaN`; list columns use an empty list.
All list columns are in IMDb order (for `cast`: billing order). Name and ID lists are aligned
(`directors[i]` is the person with ID `director_ids[i]`).

| Column | Type | Meaning | Source | Missing |
|---|---|---|---|---|
| `movieId` | int32 | MovieLens movie ID (key, joins with the ratings) | MovieLens `movies.csv` | none |
| `imdbId` | string | IMDb ID, `tt` + 7 or 8 digits (e.g. `tt0114709`) | MovieLens `links.csv`, formatted; 65 IDs corrected by title + year matching | none |
| `tmdbId` | Int32 | The Movie Database ID | MovieLens `links.csv` | 82 |
| `title` | string | Movie title as on IMDb (`primaryTitle`); sometimes in the original language | IMDb `title.basics` | none |
| `title_ml` | string | MovieLens title without the year (articles may be at the end, e.g. `Living Daylights, The`) | MovieLens `movies.csv` | none |
| `year` | Int16 | Release year from the MovieLens title; IMDb `startYear` when MovieLens has none | MovieLens, IMDb `title.basics` | 3 |
| `runtime` | Int16 | Running time in minutes | IMDb `title.basics` | 211 |
| `titleType` | string | `movie` or `tvMovie` (made-for-TV film) | IMDb `title.basics` | none |
| `genres` | list of strings | MovieLens genres (18 labels, `IMAX` removed); for movies without MovieLens genres, IMDb genres translated to MovieLens names | MovieLens `movies.csv`, IMDb | 68 empty |
| `imdb_genres` | list of strings | Original IMDb genres (richer vocabulary, e.g. Biography, History, Sport) | IMDb `title.basics` | 82 empty |
| `directors` / `director_ids` | list of strings | Directors' names / IMDb person IDs (`nm...`) | IMDb `title.crew` + `name.basics` | 135 empty |
| `writers` / `writer_ids` | list of strings | Writers' names / IMDb person IDs | IMDb `title.crew` + `name.basics` | 3,639 empty |
| `cast` / `cast_ids` | list of strings | Main actors and actresses (at most 10), in billing order / IMDb person IDs | IMDb `title.principals` + `name.basics` | 5,802 empty (97% documentaries) |
| `imdb_rating` | float32 | IMDb average user rating (1–10) | IMDb `title.ratings` | 75 |
| `imdb_votes` | Int32 | Number of IMDb votes behind `imdb_rating` | IMDb `title.ratings` | 75 |
| `ml_num_ratings` | int32 | Number of MovieLens ratings in `ratings/` (0 = never rated) | computed from `ratings/` | none |
| `ml_mean_rating` | float32 | Mean MovieLens rating (0.5–5) | computed from `ratings/` | 2,891 (movies with no rating) |

A handful of person IDs (5) have no name in `name.basics`; their name is missing inside the names list.

### `ratings/`

Sorted by `userId`, then `movieId`. Exactly one rating per (user, movie).

| Column | Type | Meaning | Source | Missing |
|---|---|---|---|---|
| `userId` | int32 | MovieLens user ID (200,947 users) | MovieLens `ratings.csv` | none |
| `movieId` | int32 | MovieLens movie ID; every value exists in `movies.parquet` | MovieLens `ratings.csv`; 21 duplicate IDs remapped to the kept ID | none |
| `rating` | float32 | Rating from 0.5 to 5.0 stars, in steps of 0.5 | MovieLens `ratings.csv` | none |
| `timestamp` | int64 | Time of the rating, in seconds since 1970-01-01 UTC (1995-01-09 to 2023-10-13); convert with `pd.to_datetime(ratings["timestamp"], unit="s")` | MovieLens `ratings.csv` | none |

All counts of every cleaning step are in `data/processed/preprocessing_log.csv` and in Part 1 of the notebook
(87,585 MovieLens movies → 77,319 movies; 31,688,608 of 32,000,204 ratings kept).

## Recommenders (Part 2)

Part 2 compares K-means (genre profiles), PCY (frequent movie pairs), biased matrix factorization with SGD and a
popularity baseline, plus a hybrid that fuses the four rankings with reciprocal rank fusion (`1 / (60 + rank)`,
equal weights). All methods use the same seeded user sample and a per-user chronological 70/10/20 split
(train / validation / test). Metrics: Precision, Recall and NDCG@10, candidate recall and reduction, runtime;
RMSE/MAE for matrix factorization; Davies–Bouldin index for the clusters.

```bash
python recommender.py --users 300 --epochs 5 --eval-users 100   # inside the conda environment
python -m unittest discover -s tests -v
```

Or run Part 2 in the notebook, which also lets you look up the Top-10 of any sampled user for each method.
