import unittest

from causal_testing_pipeline.corrections.multitest_engine import adjust_p_values


class TestMultitestEngine(unittest.TestCase):
    def test_fdr_bh_adjustment(self) -> None:
        raw = [0.001, 0.01, 0.04, 0.25, 0.80]
        res = adjust_p_values(raw, alpha=0.05, method="fdr_bh")

        self.assertEqual(len(res.adjusted_p_values), 5)
        self.assertTrue(res.rejected[0])
        self.assertTrue(res.rejected[1])
        self.assertFalse(res.rejected[3])
        self.assertFalse(res.rejected[4])

    def test_invalid_p_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            adjust_p_values([0.1, 1.5])


if __name__ == "__main__":
    unittest.main()
