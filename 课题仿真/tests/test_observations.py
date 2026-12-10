"""公开观测的符号、尺度与快拍平均验算。"""

import unittest

import numpy as np

from towed_array.observations import observe


class ObservationTests(unittest.TestCase):
    def test_nominal_phase_is_removed_before_scaling(self):
        z = np.array([[[1], [1]], [[1], [1]], [[(1 - 1j) / np.sqrt(2)], [-1j]]])
        result = observe(z, [100, 200], [0, 0.00125, 0.0025], 200)
        np.testing.assert_allclose(result.phase_rad, [[np.pi / 4, np.pi / 2], [0, 0]], atol=1e-15)
        np.testing.assert_allclose(result.differences, [[-np.pi / 2, -np.pi / 2], [0, 0]], atol=1e-15)

    def test_takes_argument_after_complex_snapshot_average(self):
        z = np.array([[[1, 1]], [[1 + 1j, 1 - 3j]]])
        result = observe(z, [100], [0, 0], 200)
        np.testing.assert_allclose(result.phase_rad, [[-np.pi / 4]], atol=1e-15)
        np.testing.assert_allclose(result.differences, [[np.pi / 2]], atol=1e-15)
