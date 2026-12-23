import csv
import math
import unittest

from src.evaluate import evaluate, score
from src.preprocess import ROOT


class TestMetrics(unittest.TestCase):
    def test_known_errors(self):
        self.assertEqual(score([1, 3], [1, 5]), (1, 1.414214, -1))
        self.assertTrue(math.isnan(score([2, 2], [2, 2])[2]))

    def test_invalid_vectors(self):
        for values in ([], [1], [1, float("nan")]):
            with self.assertRaises(ValueError):
                score([1, 2], values)

    def test_published_scores(self):
        for horizon in (1, 5, 10, 30):
            folder = ROOT / "results" / f"{horizon}s"
            with (folder / "metrics.csv").open() as stream:
                expected = list(csv.DictReader(stream))
            actual = [
                row
                for split in ("validation", "test")
                for row in evaluate(folder, split)
            ]
            for old, new in zip(expected, actual, strict=True):
                for key in ("split", "model", "n"):
                    self.assertEqual(old[key], str(new[key]))
                for key in ("mae_pp", "rmse_pp", "r2"):
                    self.assertAlmostEqual(float(old[key]), new[key], delta=0.000002)
