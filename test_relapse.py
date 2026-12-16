import itertools
import unittest

import torch

from relapse import repair, select


class AuditTests(unittest.TestCase):
    def test_all_binary_two_head_two_pair_audits(self):
        for bits in itertools.product([False, True], repeat=8):
            pred = torch.tensor(bits).reshape(2, 2, 2)
            for truth in itertools.product([0, 1], repeat=2):
                y = torch.tensor(truth)
                winner, cost = select(pred, lambda mask: y[mask])
                scores = (pred == y).sum((1, 2))
                self.assertEqual(winner, int(scores.argmax()))
                self.assertEqual(cost, int((pred[0].sum(0) != pred[1].sum(0)).sum()))

    def test_opposite_flips_need_no_labels(self):
        pred = torch.tensor([[[True], [False]], [[False], [True]]])
        self.assertEqual(select(pred, lambda _: self.fail("Unnecessary query")), (0, 0))

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            select(torch.tensor([[[True]], [[False]]]), lambda _: torch.tensor([2]))

    def test_repair_preserves_unaffected_axis_and_feasible_heads(self):
        w = torch.tensor([3., 4.], dtype=torch.double)
        mid = torch.eye(2, dtype=w.dtype)
        diff = torch.tensor([[1., 0.], [1., 0.]], dtype=w.dtype)
        v = repair(w, mid, diff, 0.5)
        torch.testing.assert_close(v, torch.tensor([0.5, 4.], dtype=w.dtype))
        self.assertTrue(torch.equal(v, repair(v, mid, diff, 0.5)))
        with self.assertRaises(ValueError):
            repair(w, mid, diff, float("nan"))
