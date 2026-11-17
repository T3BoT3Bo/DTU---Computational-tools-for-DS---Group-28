import unittest
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from recommender import METHODS, RecommenderComparison, chronological_split, pcy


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
        train, validation, test = chronological_split(ratings)
        partitions = [
            set(zip(part.userId, part.movieId))
            for part in (train, validation, test)
        ]
        self.assertTrue(partitions[0].isdisjoint(partitions[1]))
        self.assertTrue(partitions[0].isdisjoint(partitions[2]))
        self.assertTrue(partitions[1].isdisjoint(partitions[2]))
        self.assertEqual(sum(map(len, partitions)), len(ratings))
        for u in ratings.userId.unique():
            self.assertLess(train[train.userId == u].timestamp.max(),
                            validation[validation.userId == u].timestamp.min())
            self.assertLess(validation[validation.userId == u].timestamp.max(),
                            test[test.userId == u].timestamp.min())
        movies = pd.DataFrame({'movieId': range(1, 11), 'genres': [['Drama']] * 10})
        model = RecommenderComparison(epochs=3, support=2, clusters=2).fit(
            train, movies, validation=validation)
        self.assertNotIn(10, model.item_index)
        for method in METHODS:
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
        model.popular = np.array([3, 2, 1])
        model.items = np.array([1, 2, 3])
        model.predict = lambda user, items: [5, 3, 3]
        scores = model.scores(1, 'hybrid')
        self.assertAlmostEqual(scores[1], 2 / 61 + 2 / 63)
        self.assertAlmostEqual(scores[2], 1 / 61 + 3 / 62)
        self.assertAlmostEqual(scores[3], 1 / 61 + 1 / 62 + 1 / 63)
        self.assertEqual(model.recommend(1, 'hybrid'), [2, 1, 3])
        model.likes[1] = []
        self.assertEqual(model.recommend(1, 'pcy'), [])
        self.assertAlmostEqual(model.scores(1, 'hybrid')[1], 1 / 61 + 2 / 63)


if __name__ == '__main__':
    unittest.main()
