"""Fidelity regression tests: invented data only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation.fidelity_common import count_list, resolve_rerun_dir
from src.evaluation.fidelity_ks import tvd
from src.evaluation.fidelity_mmd import first_item, gaussian_kernel_mean, mmd2_gaussian


class FidelityRegressionTests(unittest.TestCase):
    def test_tvd_known_distributions(self):
        a = pd.Series(["A", "A", "B", "B"])
        b = pd.Series(["A", "A", "A", "C"])
        self.assertAlmostEqual(tvd(a, b), 0.5)
        self.assertEqual(tvd(a, a), 0)
        self.assertEqual(tvd(a, pd.Series(["C"])), 1)

    def test_legacy_list_parsing(self):
        cells = pd.Series([[], "[]", None, "['001', '002']", "invalid", ""])
        self.assertEqual(count_list(cells).tolist(), [0, 0, 0, 2, 1, 0])
        self.assertEqual(first_item(cells).tolist(), ["NONE", "[]", "NONE", "001", "invalid", "NONE"])

    def test_chunked_kernel_matches_dense_reference(self):
        x = np.array([[0., 0.], [1., 2.], [3., 4.]])
        y = np.array([[0., 1.], [2., 2.]])
        def dense(a, b):
            dist = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
            return np.exp(-dist / (2 * 1.5 ** 2)).mean()
        for chunk in (1, 2, 1000):
            self.assertAlmostEqual(gaussian_kernel_mean(x, y, sigma=1.5, chunk=chunk), dense(x, y))
        self.assertAlmostEqual(mmd2_gaussian(x, y, 1.5), dense(x, x) + dense(y, y) - 2 * dense(x, y))
        self.assertAlmostEqual(mmd2_gaussian(x, x), 0)

    def test_invalid_kernel_parameters(self):
        x = np.array([[1.]])
        for sigma in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gaussian_kernel_mean(x, x, sigma=sigma)
        with self.assertRaises(ValueError):
            gaussian_kernel_mean(x, x, chunk=0)
        with self.assertRaises(ValueError):
            gaussian_kernel_mean(x[:0], x)

    def test_rerun_directory_preserves_archived_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            old = base / "outputs" / "eval" / "fidelity_mmd.csv"
            old.parent.mkdir(parents=True)
            old.write_text("historical\n")
            new = resolve_rerun_dir(base, "outputs/eval/reruns/legacy")
            self.assertTrue(new.is_dir())
            with self.assertRaises(ValueError):
                resolve_rerun_dir(base, "outputs/eval")
            self.assertEqual(old.read_text(), "historical\n")


if __name__ == "__main__":
    unittest.main()
