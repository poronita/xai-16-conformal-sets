"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_stricter_target_never_shrinks_sets(self):
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(4), 200)
        y = rng.integers(0, 4, 200)
        loose = prediction_sets(p, y, p, 0.3).sum()
        strict = prediction_sets(p, y, p, 0.05).sum()
        self.assertGreaterEqual(strict, loose)

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
