"""Movie recommendation experiments (NumPy + DuckDB)."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

BASE_METHODS = ('popularity', 'kmeans', 'pcy', 'mf')
METHODS = (*BASE_METHODS, 'hybrid')
RRF_OFFSET = 60


def chronological_split(ratings, val_fraction=0.1, test_fraction=0.2):
    """Hold out validation and test windows per user; users need at least five observations."""
    if not 0 <= val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError(
            'val_fraction and test_fraction must be in [0, 1) and test_fraction > 0')
    if val_fraction + test_fraction >= 1:
        raise ValueError('val_fraction + test_fraction must be smaller than 1')
    ordered = ratings.sort_values(['userId', 'timestamp', 'movieId']).copy()
    sizes = ordered.groupby('userId')['movieId'].transform('size')
    ordered = ordered[sizes >= 5].copy()
    sizes = ordered.groupby('userId')['movieId'].transform('size')
    train_frames = []
    val_frames = []
    test_frames = []
    for _, group in ordered.groupby('userId', sort=False):
        n = len(group)
        test_count = max(1, int(np.floor(n * test_fraction)))
        val_count = max(1, int(np.floor(n * val_fraction))
                        ) if val_fraction > 0 else 0
        while val_fraction > 0 and test_count + val_count >= n:
            if val_count > 1:
                val_count -= 1
            elif test_count > 1:
                test_count -= 1
            else:
                break
        if val_count == 0:
            split_index = n - test_count
            train_frames.append(group.iloc[:split_index])
            test_frames.append(group.iloc[split_index:])
        else:
            test_start = n - test_count
            val_start = test_start - val_count
            train_frames.append(group.iloc[:val_start])
            val_frames.append(group.iloc[val_start:test_start])
            test_frames.append(group.iloc[test_start:])
    train = pd.concat(
        train_frames, ignore_index=True) if train_frames else ordered.iloc[0:0].copy()
    val = pd.concat(
        val_frames, ignore_index=True) if val_frames else ordered.iloc[0:0].copy()
    test = pd.concat(
        test_frames, ignore_index=True) if test_frames else ordered.iloc[0:0].copy()
    return (train.sort_values(['userId', 'timestamp', 'movieId']).reset_index(drop=True),
            val.sort_values(['userId', 'timestamp', 'movieId']
                            ).reset_index(drop=True),
            test.sort_values(['userId', 'timestamp', 'movieId']).reset_index(drop=True))


# Backwards-compatible wrapper: keep the earlier two-way split behaviour when needed.
def chronological_split_legacy(ratings, test_fraction=0.2):
    """Return (train, test) using the original single-holdout logic."""
    ordered = ratings.sort_values(['userId', 'timestamp', 'movieId']).copy()
    sizes = ordered.groupby('userId')['movieId'].transform('size')
    ordered = ordered[sizes >= 5].copy()
    sizes = ordered.groupby('userId')['movieId'].transform('size')
    position = ordered.groupby('userId').cumcount()
    test = position >= sizes - \
        np.maximum(1, np.floor(sizes * test_fraction).astype(int))
    return ordered[~test].copy(), ordered[test].copy()


def pcy(baskets, support=5, buckets=1000003):
    """Exact frequent pairs; hash collisions only admit extra pass-two candidates."""
    if support < 1 or buckets < 1:
        raise ValueError('support and buckets must be positive')
    baskets = [sorted(set(b)) for b in baskets]
    singles = Counter()
    counts = np.zeros(buckets, dtype=np.int64)

    def bucket(a, b):
        return (int(a) * 73856093 + int(b) * 19349663) % buckets
    for basket in baskets:
        singles.update(basket)
        for a, b in combinations(basket, 2):
            counts[bucket(a, b)] += 1
    bitmap = counts >= support
    del counts
    candidates = Counter()
    for basket in baskets:
        frequent = [i for i in basket if singles[i] >= support]
        for a, b in combinations(frequent, 2):
            if bitmap[bucket(a, b)]:
                candidates[a, b] += 1
    pairs = {pair: n for pair, n in candidates.items() if n >= support}
    return pairs, {'counted_pair_candidates': len(candidates), 'frequent_pairs': len(pairs),
                   'frequent_bucket_fraction': float(bitmap.mean())}


def kmeans(features, k=8, seed=28, iterations=50):
    rng = np.random.default_rng(seed)
    k = min(k, len(features))
    centers = features[rng.choice(len(features), k, replace=False)].copy()
    previous = None
    for _ in range(iterations):
        distance = (
            (features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distance.argmin(axis=1)
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels.copy()
        for cluster in range(k):
            members = features[labels == cluster]
            centers[cluster] = members.mean(axis=0) if len(
                members) else features[rng.integers(len(features))]
    return labels


def davies_bouldin(features, labels):
    groups = [features[labels == c] for c in np.unique(labels)]
    if len(groups) < 2:
        return float('nan')
    centers = np.array([g.mean(axis=0) for g in groups])
    radii = np.array([np.linalg.norm(g - c, axis=1).mean()
                     for g, c in zip(groups, centers)])
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    ratios = np.divide(radii[:, None] + radii[None, :], distances,
                       out=np.full_like(distances, np.inf), where=distances != 0)
    return float(ratios.max(axis=1).mean())


class RecommenderComparison:
    def __init__(self, factors=16, epochs=5, clusters=8, support=5, seed=28,
                 basket_limit=100, learning_rate=.01, popularity_m=20):
        self.factors, self.epochs, self.clusters = factors, epochs, clusters
        self.support, self.seed = support, seed
        self.basket_limit = basket_limit
        self.learning_rate, self.popularity_m = learning_rate, popularity_m

    def fit(self, train, movies, validation=None):
        started = perf_counter()
        self.movies = movies.set_index('movieId')
        self.users = np.sort(train.userId.unique())
        self.items = np.sort(train.movieId.unique())
        self.user_index = {int(u): i for i, u in enumerate(self.users)}
        self.item_index = {int(m): i for i, m in enumerate(self.items)}
        self.seen = train.groupby('userId').movieId.apply(set).to_dict()
        # Training-only weighted popularity avoids full-dataset metadata statistics.
        stats = train.groupby('movieId').rating.agg(['count', 'mean'])
        self.mean = float(train.rating.mean())
        popularity = (stats['count'] * stats['mean'] +
                      self.popularity_m * self.mean) / (
                          stats['count'] + self.popularity_m)
        self.popular = popularity.sort_values(
            ascending=False, kind='stable').index.to_numpy()
        self.popularity_seconds = perf_counter() - started
        started = perf_counter()
        genres = sorted({g for gs in movies.genres for g in gs})
        genre_index = {g: i for i, g in enumerate(genres)}
        item_genres = np.zeros(
            (len(self.items), len(genres)), dtype=np.float32)
        for i, m in enumerate(self.items):
            gs = self.movies.loc[m, 'genres']
            for g in gs:
                item_genres[i, genre_index[g]] = 1 / max(1, len(gs))
        ui = train.userId.map(self.user_index).to_numpy()
        mi = train.movieId.map(self.item_index).to_numpy()
        values = train.rating.to_numpy(dtype=float)
        preferences = np.zeros(
            (len(self.users), len(genres)), dtype=np.float32)
        np.add.at(preferences, ui,
                  item_genres[mi] * np.maximum(values - 3, 0)[:, None])
        norm = np.linalg.norm(preferences, axis=1, keepdims=True)
        preferences /= np.maximum(norm, 1e-12)
        self.labels = kmeans(preferences, self.clusters, self.seed)
        self.db_index = davies_bouldin(preferences, self.labels)
        self.cluster_scores = {}
        for c in np.unique(self.labels):
            liked = train[(self.labels[ui] == c) & (values >= 4)]
            self.cluster_scores[c] = liked.movieId.value_counts().to_dict()
        self.kmeans_seconds = perf_counter() - started
        started = perf_counter()
        # Limit each basket to its most recent likes: explicit quadratic-cost control.
        liked = train[train.rating >= 4].sort_values(
            ['userId', 'timestamp', 'movieId'])
        baskets = liked.groupby('userId').tail(
            self.basket_limit).groupby('userId').movieId.apply(list)
        pairs, self.pcy_stats = pcy(baskets, self.support)
        self.neighbors = defaultdict(list)
        for (a, b), count in pairs.items():
            self.neighbors[a].append((b, count))
            self.neighbors[b].append((a, count))
        self.likes = baskets.to_dict()
        self.pcy_seconds = perf_counter() - started
        started = perf_counter()
        rng = np.random.default_rng(self.seed)
        self.p = rng.normal(0, .1, (len(self.users), self.factors))
        self.q = rng.normal(0, .1, (len(self.items), self.factors))
        self.bu = np.zeros(len(self.users))
        self.bi = np.zeros(len(self.items))
        self.training_rmse = []
        self.validation_rmse = []
        self.training_mae = []
        self.validation_mae = []
        validation_rows = validation.reset_index(
            drop=True) if validation is not None else None
        for _ in range(self.epochs):
            for row in rng.permutation(len(train)):
                u, m, rating = ui[row], mi[row], values[row]
                old_p, old_q = self.p[u].copy(), self.q[m].copy()
                error = rating - \
                    (self.mean + self.bu[u] + self.bi[m] + old_p @ old_q)
                self.bu[u] += self.learning_rate * (
                    error - .05 * self.bu[u])
                self.bi[m] += self.learning_rate * (
                    error - .05 * self.bi[m])
                self.p[u] += self.learning_rate * (
                    error * old_q - .05 * old_p)
                self.q[m] += self.learning_rate * (
                    error * old_p - .05 * old_q)
            pred = self.mean + self.bu[ui] + self.bi[mi] + \
                np.einsum('ij,ij->i', self.p[ui], self.q[mi])
            self.training_rmse.append(
                float(np.sqrt(np.mean((values - pred) ** 2))))
            self.training_mae.append(float(np.abs(values - pred).mean()))
            if validation_rows is not None:
                val_pred = np.empty(len(validation_rows))
                for user, indices in validation_rows.groupby('userId').groups.items():
                    val_pred[indices] = self.predict(
                        user, validation_rows.iloc[indices].movieId)
                val_error = validation_rows.rating.to_numpy() - val_pred
                self.validation_rmse.append(
                    float(np.sqrt(np.mean(val_error ** 2))))
                self.validation_mae.append(float(np.abs(val_error).mean()))
        self.mf_seconds = perf_counter() - started
        return self

    def predict(self, user, items):
        u = self.user_index.get(int(user))
        result = []
        for item in items:
            m = self.item_index.get(int(item))
            score = self.mean + \
                (self.bu[u] if u is not None else 0) + \
                (self.bi[m] if m is not None else 0)
            if u is not None and m is not None:
                score += self.p[u] @ self.q[m]
            result.append(score)
        return np.clip(result, .5, 5)

    def scores(self, user, method):
        """Score unseen training-catalog movies with a baseline or rank fusion."""
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        if user not in self.user_index:
            raise ValueError(f'User {user} is not in the training sample')
        seen = self.seen[user]
        if method == 'hybrid':
            fused = Counter()
            for component in BASE_METHODS:
                scores = self.scores(user, component)
                ranked = sorted(scores, key=lambda m: (-scores[m], m))
                for rank, movie in enumerate(ranked, start=1):
                    fused[movie] += 1 / (RRF_OFFSET + rank)
            return dict(fused)
        if method == 'popularity':
            return {int(m): float(len(self.popular) - i)
                    for i, m in enumerate(self.popular) if m not in seen}
        if method == 'mf':
            items = [int(m) for m in self.items if m not in seen]
            return dict(zip(items, self.predict(user, items)))
        if method == 'kmeans':
            scores = self.cluster_scores[self.labels[self.user_index[user]]]
        else:
            scores = Counter()
            for movie in self.likes.get(user, []):
                for neighbor, support in self.neighbors[movie]:
                    scores[neighbor] += support
        return {int(m): float(score) for m, score in scores.items() if m not in seen}

    def candidates(self, user, method='mf'):
        return list(self.scores(user, method))

    def recommend(self, user, method='mf', n=10):
        if n < 1:
            raise ValueError('n must be positive')
        scores = self.scores(user, method)
        return sorted(scores, key=lambda m: (-scores[m], m))[:n]

    def recommendation_table(self, user, method, n=10):
        scores = self.scores(user, method)
        ids = sorted(scores, key=lambda m: (-scores[m], m))[:n]
        table = self.movies.loc[ids, ['title', 'year', 'genres']].copy()
        table.insert(0, 'rank', range(1, len(ids) + 1))
        table.insert(0, 'userId', user)
        table.insert(0, 'method', method)
        table['score'] = [scores[m] for m in ids]
        return table.reset_index()


def evaluate(model, test, max_users=100):
    """Full training-catalog ranking; binary relevance is held-out rating >= 4."""
    relevant = test[test.rating >= 4].groupby('userId').movieId.apply(set)
    rng = np.random.default_rng(model.seed)
    users = rng.choice(relevant.index.to_numpy(), min(
        max_users, len(relevant)), replace=False)
    rows = []
    for method in METHODS:
        measurements = []
        ranking_seconds = 0.0
        for user in users:
            truth = relevant[user]
            started = perf_counter()
            scores = model.scores(user, method)
            candidates = list(scores)
            recommended = sorted(scores, key=lambda m: (-scores[m], m))[:10]
            ranking_seconds += perf_counter() - started
            hits = np.array([m in truth for m in recommended], dtype=float)
            dcg = (hits / np.log2(np.arange(len(hits)) + 2)).sum()
            ideal = (1 / np.log2(np.arange(min(10, len(truth))) + 2)).sum()
            eligible = len(model.items) - len(model.seen[user])
            measurements.append([hits.sum() / 10, hits.sum() / len(truth), dcg / ideal,
                                 len(set(candidates) & truth) / len(truth),
                                 1 - len(candidates) / max(1, eligible), len(recommended) / 10])
        means = np.mean(measurements, axis=0) if measurements else [
            float('nan')] * 6
        rows.append(dict(zip(['method', 'precision@10', 'recall@10', 'ndcg@10',
                              'candidate_recall', 'candidate_reduction', 'list_fill@10', 'ranking_seconds', 'users'],
                             [method, *means, ranking_seconds, len(users)])))
    predictions = np.empty(len(test))
    for user, indices in test.reset_index(drop=True).groupby('userId').groups.items():
        predictions[indices] = model.predict(user, test.iloc[indices].movieId)
    error = test.rating.to_numpy() - predictions
    return pd.DataFrame(rows), {'mf_rmse': float(np.sqrt(np.mean(error ** 2))),
                                'mf_mae': float(np.abs(error).mean()),
                                'cold_item_fraction': float((~test.movieId.isin(model.items)).mean())}


def run(users=300, epochs=5, eval_users=100, output='data/experiments',
        include_user=None, factors=16, clusters=8, support=5, basket_limit=100,
        learning_rate=.01, popularity_m=20, evaluation_split='test'):
    if users < 2 or epochs < 1 or eval_users < 1:
        raise ValueError(
            'Use at least two users, one epoch and one evaluation user')
    if evaluation_split not in {'validation', 'test'}:
        raise ValueError("evaluation_split must be 'validation' or 'test'")
    # Select users by a deterministic hash, optionally reserving one sample slot.
    with duckdb.connect() as con:
        if include_user is None:
            sample_query = """
                WITH selected AS (
                    SELECT userId FROM 'data/processed/ratings/*.parquet'
                    GROUP BY userId HAVING count(*) >= 5
                    ORDER BY hash(userId, 28), userId LIMIT ?
                )
                SELECT r.* FROM 'data/processed/ratings/*.parquet' r
                JOIN selected USING (userId)
            """
            sample_params = [users]
        else:
            sample_query = """
                WITH eligible AS (
                    SELECT userId FROM 'data/processed/ratings/*.parquet'
                    GROUP BY userId HAVING count(*) >= 5
                ), selected AS (
                    SELECT userId FROM eligible WHERE userId <> ?
                    ORDER BY hash(userId, 28), userId LIMIT ?
                ), sampled AS (
                    SELECT userId FROM selected
                    UNION
                    SELECT userId FROM eligible WHERE userId = ?
                )
                SELECT r.* FROM 'data/processed/ratings/*.parquet' r
                JOIN sampled USING (userId)
            """
            sample_params = [int(include_user), users - 1, int(include_user)]
        ratings = con.execute(sample_query, sample_params).df()
    if include_user is not None and int(include_user) not in set(ratings.userId):
        raise ValueError(
            f'User {include_user} is not present or has fewer than five ratings')
    movies = pd.read_parquet('data/processed/movies.parquet')
    train, val, test = chronological_split(ratings)
    model = RecommenderComparison(
        factors=factors, epochs=epochs, clusters=clusters, support=support,
        basket_limit=basket_limit, learning_rate=learning_rate,
        popularity_m=popularity_m).fit(
        train, movies, validation=val)
    evaluation_data = val if evaluation_split == 'validation' else test
    metrics, prediction = evaluate(model, evaluation_data, eval_users)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / 'ranking_metrics.csv', index=False)
    import json
    summary = dict(users=users, train_ratings=len(train), val_ratings=len(val), test_ratings=len(test),
                   evaluation_split=evaluation_split, epochs=epochs,
                   seed=model.seed, factors=model.factors, clusters=model.clusters,
                   support=model.support, basket_limit=model.basket_limit,
                   learning_rate=model.learning_rate, popularity_m=model.popularity_m,
                   training_rmse=model.training_rmse,
                   validation_rmse=model.validation_rmse,
                   training_mae=model.training_mae,
                   validation_mae=model.validation_mae,
                   davies_bouldin=model.db_index, kmeans_training_seconds=model.kmeans_seconds,
                   pcy_training_seconds=model.pcy_seconds, popularity_training_seconds=model.popularity_seconds,
                   mf_training_seconds=model.mf_seconds,
                   hybrid_rrf_offset=RRF_OFFSET, **model.pcy_stats, **prediction)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    recommendations = pd.concat([
        model.recommendation_table(int(user), method)
        for user in model.users[:5]
        for method in METHODS
    ], ignore_index=True)
    recommendations.to_csv(output / 'top10_by_algorithm.csv', index=False)
    print(metrics.to_string(index=False))
    print(summary)
    return model, metrics, recommendations


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--users', type=int, default=300)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--eval-users', type=int, default=100)
    parser.add_argument('--include-user', type=int)
    parser.add_argument('--factors', type=int, default=16)
    parser.add_argument('--clusters', type=int, default=8)
    parser.add_argument('--support', type=int, default=5)
    parser.add_argument('--basket-limit', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--popularity-m', type=int, default=20)
    parser.add_argument('--evaluation-split', choices=['validation', 'test'],
                        default='test')
    parser.add_argument('--output', default='data/experiments')
    run(**vars(parser.parse_args()))
