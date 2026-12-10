"""计划书的等长阵段、相对时延和复快拍验算。"""

import unittest

import numpy as np

from towed_array.scene import geometry, geometry_from_positions, simulate


class GeometryTests(unittest.TestCase):
    def test_nominal_array_has_zero_residual(self):
        scene = geometry(32, 1.6, 1500, 60, 0)
        np.testing.assert_array_equal(scene.positions_m, scene.nominal_positions_m)
        np.testing.assert_array_equal(scene.eta_s, 0)

    def test_bent_array_preserves_lengths_and_reference(self):
        scene = geometry(32, 1.6, 1500, 60, 12)
        lengths = np.linalg.norm(np.diff(scene.positions_m, axis=0), axis=1)
        np.testing.assert_allclose(lengths, 1.6, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(scene.positions_m[0], [0, 0])
        self.assertAlmostEqual(scene.positions_m[-1, 1], 0, places=13)
        self.assertAlmostEqual(np.max(scene.positions_m[:, 1]), 3.288, places=3)
        self.assertEqual(scene.tau_s[0], 0)
        self.assertEqual(scene.eta_s[0], 0)

    def test_three_sensor_fold_matches_hand_calculation(self):
        d = 1.6
        positions = np.array([[0, 0], [np.sqrt(3) * d / 2, d / 2], [np.sqrt(3) * d, 0]])
        scene = geometry_from_positions(positions + [5, -2], d, 1500, 60)
        expected = np.array([0, 0.5 - np.sqrt(3) / 2, 1 - np.sqrt(3) / 2]) * d / 1500
        np.testing.assert_allclose(scene.eta_s, expected, atol=1e-16, rtol=0)


class SimulationTests(unittest.TestCase):
    def test_primary_phase_uses_relative_propagation_delay(self):
        scene = geometry(2, 1, 1000, 0, 0)
        snapshots = simulate(scene, [250], 4, 0, np.random.default_rng(1), noiseless=True)
        self.assertEqual(snapshots.z.shape, (2, 1, 4))
        np.testing.assert_allclose(snapshots.primary[1] / snapshots.primary[0], 1j, atol=1e-15)
        np.testing.assert_allclose(np.abs(snapshots.primary), 1, atol=1e-15)
        np.testing.assert_array_equal(snapshots.z, snapshots.primary)

    def test_secondary_uses_same_source_with_direction_and_extra_delay(self):
        scene = geometry(2, 1, 1000, 0, 0)
        snapshots = simulate(
            scene, [250], 4, 0, np.random.default_rng(1), noiseless=True,
            secondary_amplitude=0.5, secondary_direction_deg=180, secondary_delay_s=0.001,
        )
        source = snapshots.primary[0]
        np.testing.assert_allclose(snapshots.secondary[0] / source, -0.5j, atol=1e-15)
        np.testing.assert_allclose(snapshots.secondary[1] / source, -0.5, atol=1e-15)
        np.testing.assert_array_equal(snapshots.z, snapshots.primary + snapshots.secondary)

    def test_noise_is_reproducible_and_follows_per_frequency_snr(self):
        scene = geometry(3, 1.6, 1500, 60, 12)
        first = simulate(scene, [100, 220], 20000, [-5, 10], np.random.default_rng(3))
        repeated = simulate(scene, [100, 220], 20000, [-5, 10], np.random.default_rng(3))
        np.testing.assert_array_equal(first.z, repeated.z)
        np.testing.assert_array_equal(first.z, first.primary + first.noise)
        variance = 10 ** (-np.array([-5, 10]) / 10)
        for component in (first.noise.real, first.noise.imag):
            np.testing.assert_allclose(np.mean(component**2, axis=(0, 2)), variance / 2, rtol=0.03)

    def test_scalar_snr_matches_constant_frequency_sequence(self):
        scene = geometry(3, 1.6, 1500, 60, 12)
        scalar = simulate(scene, [100, 220], 5, -5, np.random.default_rng(7))
        repeated = simulate(scene, [100, 220], 5, [-5, -5], np.random.default_rng(7))
        np.testing.assert_array_equal(scalar.z, repeated.z)
