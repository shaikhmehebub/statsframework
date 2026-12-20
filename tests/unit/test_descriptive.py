import unittest

import numpy as np

from causal_testing_pipeline.descriptive.summary_engine import profile_series


class TestDescriptiveEngine(unittest.TestCase):
    def test_profile_series_basic_and_outliers(self) -> None:
        data = np.array([10.0, 12.0, 11.0, 13.0, 12.0, 11.5, 100.0, np.nan])
        prof = profile_series(data, trimmed_proportion=0.1)

        self.assertEqual(prof.n, 7)
        self.assertEqual(prof.missing_count, 1)
        self.assertAlmostEqual(prof.median, 12.0, places=5)
        self.assertGreater(prof.mean, prof.median)
        self.assertGreaterEqual(prof.iqr_outlier_count, 1)
        self.assertTrue(prof.is_heavy_tailed)
        self.assertGreater(prof.mad_normalized, 0.0)


if __name__ == "__main__":
    unittest.main()
