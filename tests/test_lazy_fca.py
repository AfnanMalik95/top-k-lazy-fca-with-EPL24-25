"""Regression checks for interval coverage and vote selection."""

import unittest

import numpy as np

from osda.lazy_fca import CandidatePool, candidate_pool, coverage, select, winner


class LazyFCATest(unittest.TestCase):
    def test_coverage_matches_reference_at_interval_boundaries(self):
        random = np.random.default_rng(42)
        for dimensions in (1, 2, 4, 30):
            train = random.integers(0, 7, (35, dimensions))
            query = train[5]
            lower, upper = np.minimum(train, query), np.maximum(train, query)
            np.testing.assert_array_equal(
                coverage(train, lower, upper),
                coverage(train, lower, upper, fast=False),
            )

    def test_pool_excludes_opposers_and_singletons(self):
        points = np.array([[0.0], [1.0], [2.0], [6.0], [7.0]])
        labels = np.array([0, 0, 1, 1, 1])
        pool = candidate_pool(points, labels, points[0], np.array([7.0]), np.array([2, 3]))
        np.testing.assert_array_equal(pool.labels, [0])
        np.testing.assert_array_equal(pool.supporters, [[True, True, False, False, False]])

    def test_width_budget_and_distinct_support(self):
        pool = CandidatePool(
            np.array([0, 0, 0, 1, 1]),
            np.array([[1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0],
                      [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1]], dtype=bool),
            np.full(5, 2 / 3), np.array([.10, .15, .20, .22, .45]),
            np.array([.10, .15, .20, .22, .45]), np.array([3, 3]),
        )
        selected, votes = select(pool, 2, metric="New supporters", width_cap=.30)
        np.testing.assert_array_equal(selected, [0, 2, 3])
        np.testing.assert_allclose(votes, [1.0, 2 / 3])
        self.assertEqual(len(select(pool, 2, shared=True)[0]), 2)
        self.assertEqual(len(select(pool, 2, width_cap=0)[0]), 0)
        self.assertEqual(winner(np.array([.2, .2]), np.array([2, 3])), 1)


if __name__ == "__main__":
    unittest.main()
