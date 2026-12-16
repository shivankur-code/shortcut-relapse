import itertools
import unittest

import numpy as np

from audit import certify


class CertificateTests(unittest.TestCase):
    def test_against_every_completion_and_corruption(self):
        rng = np.random.default_rng(87)
        for classes in (2, 3):
            views = np.array(list(itertools.product(range(classes), repeat=4))).reshape(-1, 2, 2)
            for _ in range(200):
                pred = rng.integers(classes, size=(4, 2, 2))
                truth = rng.integers(classes, size=2)
                asked = []

                def ask(i):
                    self.assertNotIn(i, asked)
                    asked.append(i)
                    return truth[i]

                result = certify(pred, classes, ask)
                self.assertEqual(result.queries, len(asked))
                possible = views[(views[:, 0, asked] == truth[asked]).all(axis=1)]
                winner = (pred[None] == possible[:, None]).sum(axis=(2, 3)).argmax(axis=1)
                changes = (possible[:, 0] != possible[:, 1]).sum(axis=1)
                first_failure = changes[winner != result.winner].min(initial=3)
                self.assertGreater(first_failure, 0)
                self.assertEqual(result.tolerance, first_failure - 1)

    def test_opposite_views_can_tie_without_labels_but_break_immediately(self):
        result = certify([[[0], [1]], [[1], [0]]], 2, lambda _: self.fail())
        self.assertEqual((result.winner, result.queries, result.tolerance), (0, 0, 0))

    def test_early_tie_break(self):
        result = certify([[[1] * 6], [[0] * 6]], 2, lambda _: 1)
        self.assertEqual((result.winner, result.queries), (0, 3))

    def test_invalid_oracle(self):
        with self.assertRaises(ValueError):
            certify([[[0]], [[1]]], 2, lambda _: -1)
