import unittest
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from recommender import RecommenderComparison, chronological_split, pcy


class RecommenderTests(unittest.TestCase):
    def test_pcy_matches_brute_force_even_with_hash_collisions(self):
        baskets = [[1, 2, 2, 3], [1, 2], [2, 3], [3, 4]]
        counts = Counter(p for b in baskets for p in combinations(sorted(set(b)), 2))
        expected = {p: n for p, n in counts.items() if n >= 2}
        for buckets in [1, 7, 10007]:
            actual, _ = pcy(baskets, support=2, buckets=buckets)
            self.assertEqual(actual, expected)

    def test_split_and_training_exclude_future_ratings(self):
        ratings = pd.DataFrame([
            (u, m, float(3 + (u + m) % 3), m)
            for u in range(1, 5) for m in range(1, 11)
        ], columns=['userId', 'movieId', 'rating', 'timestamp'])
        train, test = chronological_split(ratings)
        self.assertTrue(set(train.index).isdisjoint(test.index))
        for u in ratings.userId.unique():
            self.assertLess(train[train.userId == u].timestamp.max(),
                            test[test.userId == u].timestamp.min())
        movies = pd.DataFrame({'movieId': range(1, 11), 'genres': [['Drama']] * 10})
        model = RecommenderComparison(epochs=3, support=2, clusters=2).fit(train, movies)
        self.assertNotIn(10, model.item_index)
        for method in ['popularity', 'mf', 'kmeans', 'pcy']:
            self.assertFalse(set(model.recommend(1, method)) & model.seen[1])
        self.assertTrue(np.isfinite(model.predict(999, [1, 999])).all())
        self.assertLess(model.training_rmse[-1], model.training_rmse[0])
        # Standalone algorithms must work even when MF scoring is unavailable.
        def fail_predict(*args):
            raise AssertionError('MF must not rank standalone candidates')
        model.predict = fail_predict
        model.seen[1] = set()
        model.labels[model.user_index[1]] = 0
        model.cluster_scores[0] = {1: 2, 2: 8, 3: 4}
        self.assertEqual(model.recommend(1, 'kmeans'), [2, 3, 1])
        model.likes[1] = [7, 8]
        model.neighbors = {7: [(1, 2), (2, 5)], 8: [(1, 4)]}
        self.assertEqual(model.recommend(1, 'pcy'), [1, 2])
        model.likes[1] = []
        self.assertEqual(model.recommend(1, 'pcy'), [])
        with self.assertRaises(ValueError):
            model.recommend(1, 'hybrid')


if __name__ == '__main__':
    unittest.main()
