# Movie Recommender – Group 28

Final project for DTU course 02807 *Computational Tools for Data Science*: a movie recommendation
system built on the MovieLens ml-32m ratings and IMDb metadata.

## Repository structure

```
├── MovieRecommender.ipynb   # all the code, run top to bottom
├── environment.yml          # conda environment with pinned package versions
├── data/
│   ├── processed/           # final clean tables used for modelling, included in git (see Data dictionary)
│   └── interim/             # checkpoints created by the notebook (not in git)
└── README.md
```

`MovieRecommender.ipynb` is organised in parts:
1. **Data preparation** – cleaning MovieLens and IMDb data and joining them.

## How to run

**Quick run (no download needed).** The clean data is included in `data/processed/`:
1. Clone the repository and create the environment (recommended, so you get the same package versions):
   ```bash
   conda env create -f environment.yml
   conda activate movie-recommender
   ```
2. Open `MovieRecommender.ipynb` in Jupyter, select the kernel *Python (movie-recommender)* and run all cells.

With `RUN_DATA_PREPARATION = False` (the default, first code cell) the data-preparation cells are skipped and the
clean tables are loaded from `data/processed/`. Note: the environment uses pandas 3; the Parquet files are best
read with the same environment.

**Full run: rebuild the clean data from the raw files** (optional, about 8 GB of downloads):
1. Create the environment as above.
2. **Download the raw data** (not included in the repository: the files are far above GitHub's 100 MB limit):
   - MovieLens ml-32m: Get the folder `ml-32m/`.
   - IMDb non-commercial datasets: `title.basics.tsv.gz`, `title.ratings.tsv.gz`, `title.crew.tsv.gz`, `name.basics.tsv.gz` and `title.principals.tsv.gz`,
     and decompress them to `.tsv`.
   - All The files are compressed and uploaded on this [Google Drive Link](https://drive.google.com/file/d/1Rq9snvwRTviRQIPzgYMHTmBMkshRy9W8/view?usp=sharing)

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
4. Set `RUN_DATA_PREPARATION = True` and run all cells. This overwrites the files in `data/processed/`.
   IMDb updates its files daily, so a new download gives slightly different counts than ours (2026-10-12).

The raw files are large (up to 4.5 GB), so the notebook reads only the needed columns with compact
types and uses DuckDB for the biggest files. It was developed on a laptop with 8 GB of RAM; the whole
data preparation (Part 1) runs in about 30 s with about 1.5 GB peak memory.

## Data sources and versions

| Source | Version / download date | Licence |
|---|---|---|
| MovieLens ml-32m | released Oct 2023 (ratings 1995–Oct 2023) | research use only |
| IMDb non-commercial datasets | downloaded **2026-10-12** (files are updated daily, so later downloads may give slightly different numbers) | non-commercial use only |

Dataset
F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

IMDb data: <https://developer.imdb.com/non-commercial-datasets/> (consulted 12/10/2026)

The clean tables in `data/processed/` are transformations of these datasets and are distributed under the same
conditions: the MovieLens data under the MovieLens usage licence (research use only, no commercial use, citation
required), the IMDb data for personal and non-commercial use only.

## Data dictionary

The data preparation produces three files in `data/processed/`:

| File | Content | Size | In git |
|---|---|---|---|
| `movies.parquet` | one row per movie (77,330 rows) | 20 MB | yes |
| `ratings/` (4 files `part-0.parquet` … `part-3.parquet`) | one row per (user, movie) rating (31,688,601 rows), split into 4 files of about 39 MB because GitHub refuses files above 100 MB; each user is entirely in one file | 157 MB | yes |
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
| `runtime` | Int16 | Running time in minutes | IMDb `title.basics` | 213 |
| `titleType` | string | `movie` or `tvMovie` (made-for-TV film) | IMDb `title.basics` | none |
| `genres` | list of strings | MovieLens genres (18 labels, `IMAX` removed); for movies without MovieLens genres, IMDb genres translated to MovieLens names | MovieLens `movies.csv`, IMDb | 67 empty |
| `imdb_genres` | list of strings | Original IMDb genres (richer vocabulary, e.g. Biography, History, Sport) | IMDb `title.basics` | 81 empty |
| `directors` / `director_ids` | list of strings | Directors' names / IMDb person IDs (`nm...`) | IMDb `title.crew` + `name.basics` | 131 empty |
| `writers` / `writer_ids` | list of strings | Writers' names / IMDb person IDs | IMDb `title.crew` + `name.basics` | 3,641 empty |
| `cast` / `cast_ids` | list of strings | Main actors and actresses (at most 10), in billing order / IMDb person IDs | IMDb `title.principals` + `name.basics` | 5,799 empty (97% documentaries) |
| `imdb_rating` | float32 | IMDb average user rating (1–10) | IMDb `title.ratings` | 77 |
| `imdb_votes` | Int32 | Number of IMDb votes behind `imdb_rating` | IMDb `title.ratings` | 77 |
| `ml_num_ratings` | int32 | Number of MovieLens ratings in `ratings/` (0 = never rated) | computed from `ratings/` | none |
| `ml_mean_rating` | float32 | Mean MovieLens rating (0.5–5) | computed from `ratings/` | 2,892 (movies with no rating) |

A handful of person IDs (5) have no name in `name.basics`; their name is missing inside the names list.

### `ratings/`

Sorted by `userId`, then `movieId`. Exactly one rating per (user, movie).

| Column | Type | Meaning | Source | Missing |
|---|---|---|---|---|
| `userId` | int32 | MovieLens user ID (200,947 users) | MovieLens `ratings.csv` | none |
| `movieId` | int32 | MovieLens movie ID; every value exists in `movies.parquet` | MovieLens `ratings.csv`; 21 duplicate IDs remapped to the kept ID | none |
| `rating` | float32 | Rating from 0.5 to 5.0 stars, in steps of 0.5 | MovieLens `ratings.csv` | none |
| `timestamp` | int64 | Time of the rating, in seconds since 1970-01-01 UTC (1995-01-09 to 2023-10-13); convert with `pd.to_datetime(ratings["timestamp"], unit="s")` | MovieLens `ratings.csv` | none |

### What was removed and why (summary)

From 87,585 MovieLens movies to 77,330:
144 movies whose IMDb ID no longer exists and could not be recovered, 21 duplicates merged into another
`movieId`, 10,059 titles that are not `movie`/`tvMovie` on IMDb (shorts, videos, TV series/episodes, TV specials),
31 adult titles. Ratings of removed movies were dropped (310,929, i.e. 0.97%); for the merged duplicates, users who
rated both copies keep only their most recent rating (674 ratings). No minimum number of ratings per user or movie
is applied. Details and all counts: Part 1 of the notebook and `preprocessing_log.csv`.

## Baseline and hybrid recommenders (Part 2)

Part 2 compares genre-based K-means, two-pass PCY, and biased matrix factorization
with SGD, alongside a popularity baseline and a hybrid of all four methods.
K-means ranks cluster movie-like counts, PCY ranks summed frequent-pair supports,
and matrix factorization ranks predicted ratings. Short lists are allowed.

The hybrid sums `1 / (60 + rank)` across the four baseline rankings for each
candidate. Ranks start at one and each baseline has equal weight. A movie absent
from a baseline contributes zero for that baseline. The offset is fixed, and
hybrid scores are used for ranking.

```bash
.venv/bin/python recommender.py --users 300 --epochs 5 --eval-users 100
.venv/bin/python -m unittest discover -s tests -v
```

Run Part 2 in `MovieRecommender.ipynb` to compare the algorithms and look up a
user's results from each method. Outputs in `data/experiments/` are
`ranking_metrics.csv`, `summary.json`, and `top10_by_algorithm.csv` (five users).
The existing NumPy, pandas and DuckDB dependencies are sufficient.

All methods use the same deterministic user sample and approximate 70/10/20
chronological split per user. The oldest ratings train the models, the next
window tracks MF validation RMSE and MAE, and the newest window supplies final
test metrics. Ranking metrics use held-out ratings >= 4 as relevant. Recall
includes unseen test-only movies, and precision always divides by ten. List
fill measures short lists. RMSE and MAE apply to matrix factorization. PCY baskets
are capped at 100 recent training likes with a minimum support of five. K-means
uses eight clusters.
