"""独立功率分量、先逐频计算及批量时延评价验算。"""

import unittest

import numpy as np

from towed_array.evaluation import coherent_loss_db, delay_rmse_us, evaluate
from towed_array.scene import Snapshots, geometry, simulate


class EvaluationTests(unittest.TestCase):
    def test_delay_rmse_includes_reference_and_supports_batches(self):
        truth = np.zeros(2)
        np.testing.assert_allclose(delay_rmse_us([[0, 0], [0, 1e-3]], truth), [0, 1000 / np.sqrt(2)])
        self.assertIsInstance(delay_rmse_us(truth, truth), float)

    def test_loss_averages_per_frequency_db_and_supports_batches(self):
        truth = np.zeros(2)
        expected = -5 * np.log10(0.75 * 0.25)
        result = coherent_loss_db([[0, 0], [0, 1e-3]], truth, [1000 / 6, 1000 / 3])
        np.testing.assert_allclose(result, [0, expected], atol=1e-12)
        self.assertIsInstance(coherent_loss_db(truth, truth, [100]), float)

    def test_output_uses_sum_of_nuisance_components_then_averages_db(self):
        scene = geometry(2, 1, 1000, 90, 0)
        primary = np.ones((2, 2, 2), dtype=complex)
        noise = np.broadcast_to(np.array([1, 2])[None, :, None], primary.shape).astype(complex)
        secondary = np.broadcast_to(np.array([1, -1])[None, :, None], primary.shape).astype(complex)
        snapshots = Snapshots(z=primary + noise + secondary, primary=primary, noise=noise, secondary=secondary)
        result = evaluate(snapshots, scene, [100, 200], scene.eta_s)
        self.assertAlmostEqual(result["output_sinr_db"], -10 * np.log10(2), places=12)

    def test_truth_compensation_aligns_primary_on_bent_array(self):
        scene = geometry(3, 1.6, 1500, 60, 30)
        clean = simulate(scene, [220], 4, 0, np.random.default_rng(5), noiseless=True)
        noise = np.zeros_like(clean.primary)
        noise[0] = 1
        snapshots = Snapshots(z=clean.primary + noise, primary=clean.primary, noise=noise, secondary=clean.secondary)
        result = evaluate(snapshots, scene, [220], scene.eta_s)
        self.assertAlmostEqual(result["output_sinr_db"], 20 * np.log10(3), places=12)

    def test_noiseless_metrics_report_undefined_sinr(self):
        scene = geometry(3, 1.6, 1500, 60, 30)
        snapshots = simulate(scene, [200], 4, 0, np.random.default_rng(5), noiseless=True)
        result = evaluate(snapshots, scene, [200], scene.eta_s)
        self.assertEqual(result["delay_rmse_us"], 0)
        self.assertAlmostEqual(result["coherent_loss_db"], 0, places=12)
        self.assertIsNone(result["output_sinr_db"])
