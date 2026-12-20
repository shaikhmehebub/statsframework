import unittest

import numpy as np

from causal_testing_pipeline.hypothesis_testing.decision_tree import (
    run_categorical_test,
    run_group_comparison,
    run_one_sample_test,
    run_proportion_test,
)


class TestDecisionTree(unittest.TestCase):
    def test_two_normal_equal_var_routes_to_students_t(self) -> None:
        rng = np.random.default_rng(123)
        a = rng.normal(loc=20.0, scale=2.0, size=60)
        b = rng.normal(loc=25.0, scale=2.0, size=75)
        res = run_group_comparison(a, b, alpha=0.05)

        self.assertEqual(res.test_name, "students_t_test")
        self.assertTrue(res.is_parametric)
        self.assertTrue(res.is_significant)

    def test_two_normal_unequal_var_routes_to_welch(self) -> None:
        rng = np.random.default_rng(123)
        a = rng.normal(loc=20.0, scale=1.0, size=80)
        b = rng.normal(loc=25.0, scale=6.0, size=90)
        res = run_group_comparison(a, b, alpha=0.05)

        self.assertEqual(res.test_name, "welchs_t_test")
        self.assertTrue(res.is_parametric)
        self.assertTrue(res.is_significant)

    def test_two_skewed_groups_route_to_mann_whitney(self) -> None:
        rng = np.random.default_rng(123)
        a = rng.exponential(scale=5.0, size=100)
        b = rng.exponential(scale=12.0, size=120)
        res = run_group_comparison(a, b, alpha=0.05)

        self.assertEqual(res.test_name, "mann_whitney_u")
        self.assertFalse(res.is_parametric)
        self.assertTrue(res.is_significant)

    def test_three_groups_anova_and_kruskal(self) -> None:
        rng = np.random.default_rng(7)
        g1 = rng.normal(10.0, 1.5, 40)
        g2 = rng.normal(10.2, 1.5, 40)
        g3 = rng.normal(14.0, 1.5, 40)
        res_anova = run_group_comparison(g1, g2, g3, alpha=0.05)
        self.assertEqual(res_anova.test_name, "one_way_anova")
        self.assertTrue(res_anova.is_significant)

        s1 = rng.exponential(2.0, 50)
        s2 = rng.exponential(2.0, 50)
        s3 = rng.exponential(8.0, 50)
        res_kw = run_group_comparison(s1, s2, s3, alpha=0.05)
        self.assertEqual(res_kw.test_name, "kruskal_wallis")
        self.assertTrue(res_kw.is_significant)

    def test_categorical_chi_square_and_fisher(self) -> None:
        table_large = np.array([[40, 10], [15, 35]])
        res_chi = run_categorical_test(table_large)
        self.assertEqual(res_chi.test_name, "chi_square")
        self.assertTrue(res_chi.is_significant)

        table_sparse = np.array([[1, 9], [8, 2]])
        res_fisher = run_categorical_test(table_sparse)
        self.assertEqual(res_fisher.test_name, "fishers_exact")
        self.assertTrue(res_fisher.is_significant)

    def test_one_sample_and_proportion_z_tests(self) -> None:
        rng = np.random.default_rng(99)
        sample = rng.normal(52.0, 4.0, size=50)
        res_z = run_one_sample_test(sample, popmean=45.0)
        self.assertEqual(res_z.test_name, "one_sample_z_test")
        self.assertTrue(res_z.is_significant)

        res_prop = run_proportion_test(20, 200, 60, 250)
        self.assertEqual(res_prop.test_name, "two_proportion_z_test")
        self.assertTrue(res_prop.is_significant)


if __name__ == "__main__":
    unittest.main()
