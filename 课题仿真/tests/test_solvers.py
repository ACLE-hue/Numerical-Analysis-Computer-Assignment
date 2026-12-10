import unittest

import numpy as np

from towed_array.solvers import DelaySolver


class DelaySolverTests(unittest.TestCase):
    def setUp(self):
        self.solver = DelaySolver(3, [1.0, 2.0], 1.0)
        self.differences = np.array([[1.0, 3.0], [4.0, 0.0]])

    def test_unregularized_estimates_match_analytical_weighted_accumulation(self):
        for weighted, expected_u in ((False, [0.0, 2.0, 4.0]), (True, [0.0, 2.6, 3.4])):
            for method in ('analytic', 'qr', 'svd', 'normal'):
                with self.subTest(weighted=weighted, method=method):
                    eta_s = self.solver.estimate(self.differences, weighted=weighted, method=method)
                    np.testing.assert_allclose(eta_s * (2 * np.pi), expected_u, atol=1e-13)

    def test_weighted_regularization_uses_mean_data_and_curvature_norms(self):
        # The gradient mean stays at 1.7 and its difference halves at λ=5/8.
        expected_u = [0.0, 2.15, 3.4]
        for method in ('qr', 'svd', 'normal'):
            with self.subTest(method=method):
                eta_s = self.solver.estimate(self.differences, 5 / 8, weighted=True, method=method)
                np.testing.assert_allclose(eta_s * (2 * np.pi), expected_u, atol=1e-13)

    def test_batch_preserves_all_leading_axes_and_the_reference_sensor(self):
        multipliers = np.array([[1.0, -2.0, 3.0], [0.0, 0.5, -1.0]])
        differences = multipliers[..., None, None] * self.differences
        expected_u = multipliers[..., None] * np.array([0.0, 2.15, 3.4])

        eta_s = self.solver.estimate(differences, 5 / 8, weighted=True)

        self.assertEqual(eta_s.shape, (2, 3, 3))
        np.testing.assert_array_equal(eta_s[..., 0], 0.0)
        np.testing.assert_allclose(eta_s * (2 * np.pi), expected_u, atol=1e-13)

    def test_regularization_averages_curvature_rows(self):
        solver = DelaySolver(4, [1.0], 1.0)
        # For λ=2/3 the data and curvature coefficients are both 1/3.
        # The smoothed gradients of [3, 0, 3] at equal coefficients are [2.25, 1.5, 2.25].
        eta_s = solver.estimate([[3.0], [0.0], [3.0]], 2 / 3)

        np.testing.assert_allclose(eta_s * (2 * np.pi), [0.0, 2.25, 3.75, 6.0], atol=1e-13)

    def test_diagnostics_compare_methods_and_the_observation_perturbation_bound(self):
        diagnostics = self.solver.diagnostics(self.differences, 5 / 8, weighted=True, seed=147)

        self.assertEqual(diagnostics['effective_rank'], 2)
        for method in ('qr', 'svd', 'normal'):
            self.assertAlmostEqual(diagnostics[f'{method}_objective'], 5.0125, places=12)
        self.assertAlmostEqual(
            diagnostics['normal_condition_number'], diagnostics['augmented_condition_number'] ** 2
        )
        self.assertLessEqual(diagnostics['qr_svd_relative_difference'], 1e-10)
        self.assertGreater(diagnostics['random_bound_ratio'], 0)
        self.assertLess(diagnostics['random_bound_ratio'], 1)
        self.assertAlmostEqual(diagnostics['leading_bound_ratio'], 1.0, places=8)

    def test_rejects_inputs_outside_solver_contract(self):
        with self.assertRaises(ValueError):
            self.solver.estimate(self.differences, 1.0, method='analytic')
        with self.assertRaises(ValueError):
            self.solver.estimate(self.differences, -1.0)
        with self.assertRaises(ValueError):
            self.solver.estimate(self.differences, method='other')
        with self.assertRaises(ValueError):
            self.solver.estimate(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            self.solver.diagnostics(self.differences[None, ...], 0)
        with self.assertRaises(ValueError):
            DelaySolver(3, [0.0, 2.0], 1.0)


if __name__ == '__main__':
    unittest.main()
