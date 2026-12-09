"""Regression checks on invented utility fixtures only."""
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.evaluation.utility_common import legacy_split, rerun_output_dir, run_rf


def reference_split(y_real, seed, n_sample=100):
    rng = np.random.RandomState(seed)
    pos = np.where(y_real == 1)[0]
    neg = np.where(y_real == 0)[0]
    n_pos = max(1, int(round(len(pos) / len(y_real) * n_sample)))
    n_neg = n_sample - n_pos

    train_pos = rng.choice(pos, size=min(n_pos, len(pos)), replace=False)
    train_neg = rng.choice(neg, size=min(n_neg, len(neg)), replace=False)
    train_idx = np.concatenate([train_pos, train_neg])

    rest = np.setdiff1d(np.arange(len(y_real)), train_idx)
    pos_rest = [i for i in rest if y_real[i] == 1]
    neg_rest = [i for i in rest if y_real[i] == 0]
    test_pos = rng.choice(pos_rest, size=min(n_pos, len(pos_rest)), replace=False) if pos_rest else []
    test_neg = rng.choice(neg_rest, size=min(n_neg, len(neg_rest)), replace=False) if neg_rest else []
    test_idx = np.array(list(test_pos) + list(test_neg))
    if len(test_idx) < n_sample:
        extra = rng.choice(np.arange(len(y_real)), size=n_sample - len(test_idx), replace=False)
        test_idx = np.concatenate([test_idx, extra])
    return train_idx, test_idx


class UtilityRegressionTests(unittest.TestCase):
    def test_split_preserves_historical_indices_for_all_seeds(self):
        labels = np.tile([0, 0, 0, 1], 200)
        for seed in range(10):
            actual = legacy_split(labels, seed)
            expected = reference_split(labels, seed)
            for got, want in zip(actual, expected):
                np.testing.assert_array_equal(got, want)
            self.assertEqual(len(actual[0]), 100)
            self.assertEqual(len(actual[1]), 100)
            self.assertEqual(len(np.intersect1d(*actual)), 0)

    def test_legacy_fallback_warns_without_changing_indices(self):
        labels = np.tile([0, 1], 60)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            actual = legacy_split(labels, 0)
        for got, want in zip(actual, reference_split(labels, 0)):
            np.testing.assert_array_equal(got, want)
        self.assertTrue(any("overlaps" in str(w.message) for w in seen))

    def test_rf_retains_metric_schema_and_seed(self):
        x = np.arange(60).reshape(-1, 1)
        y = (x[:, 0] >= 30).astype(int)
        result = run_rf("test", x, y, x, y, 42)
        self.assertEqual(set(result), {"name", "ACC", "AUROC", "seed"})
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["ACC"], 1.0)
        self.assertEqual(result["AUROC"], 1.0)

    def test_default_output_does_not_touch_historical_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            original = base / "outputs" / "eval" / "utility_mortality_simple.csv"
            original.parent.mkdir(parents=True)
            original.write_text("historical\n")
            with patch("sys.argv", ["eval"]):
                out = rerun_output_dir(base)
            self.assertEqual(out, original.parent / "reruns" / "legacy")
            self.assertEqual(original.read_text(), "historical\n")
            with patch("sys.argv", ["eval", "--output-dir", str(original.parent)]):
                with self.assertRaises(SystemExit):
                    rerun_output_dir(base)


if __name__ == "__main__":
    unittest.main()
