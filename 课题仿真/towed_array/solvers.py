"""按参考约束和相邻时延差观测求解残余时延。"""

import numpy as np
from numpy.typing import ArrayLike


def _back_substitute(upper, rhs):
    solution = np.empty_like(rhs)
    for row in range(len(upper) - 1, -1, -1):
        tail = upper[row, row + 1:] @ solution[row + 1:]
        solution[row] = (rhs[row] - tail) / upper[row, row]
    return solution


def _check_regularization(regularization):
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError('regularization must be finite and nonnegative')


class DelaySolver:
    """估计以第 0 阵元为参考的残余时延，单位为秒。"""

    def __init__(self, sensor_count: int, frequencies_hz: ArrayLike, reference_frequency_hz: float):
        frequencies = np.asarray(frequencies_hz, dtype=float)
        if not isinstance(sensor_count, (int, np.integer)) or sensor_count < 2:
            raise ValueError('sensor_count must be an integer of at least two')
        if frequencies.ndim != 1 or not frequencies.size:
            raise ValueError('frequencies_hz must be a nonempty vector')
        if not np.all(np.isfinite(frequencies) & (frequencies > 0)):
            raise ValueError('frequencies_hz must be finite and positive')
        if not np.isfinite(reference_frequency_hz) or reference_frequency_hz <= 0:
            raise ValueError('reference_frequency_hz must be finite and positive')

        self._phase_scale = 2 * np.pi * reference_frequency_hz
        self._observation_shape = (sensor_count - 1, len(frequencies))
        self._data_size = (sensor_count - 1) * len(frequencies)
        self._data_scale = np.sqrt(self._data_size)
        self._frequency_ratios = frequencies / reference_frequency_hz
        reference_embedding = np.eye(sensor_count)[:, 1:]
        differences = np.diff(reference_embedding, axis=0)
        self._data_matrix = np.tile(differences, (len(frequencies), 1)) / self._data_scale
        curvature = np.diff(reference_embedding, n=2, axis=0)
        self._penalty_matrix = curvature / np.sqrt(max(1, len(curvature)))
        self._operators = {}

    def _observations(self, differences):
        observations = np.asarray(differences)
        if observations.shape[-2:] != self._observation_shape:
            raise ValueError(f'differences must end with axes {self._observation_shape}')
        if np.iscomplexobj(observations):
            raise ValueError('differences must be real')
        observations = observations.astype(float, copy=False)
        if not np.all(np.isfinite(observations)):
            raise ValueError('differences must be finite')
        return observations

    def _augmented_system(self, regularization, weighted):
        frequency_scale = self._frequency_ratios if weighted else np.ones(self._observation_shape[1])
        row_scale = np.repeat(frequency_scale, self._observation_shape[0])
        augmented = np.vstack((
            row_scale[:, None] * self._data_matrix,
            np.sqrt(regularization) * self._penalty_matrix,
        ))
        return augmented, row_scale

    def _data_operator(self, regularization, weighted, method):
        key = (regularization, weighted, method)
        if key not in self._operators:
            matrix, row_scale = self._augmented_system(regularization, weighted)
            if method == 'qr':
                orthogonal, upper = np.linalg.qr(matrix, mode='reduced')
                operator = _back_substitute(upper, orthogonal[:self._data_size].T)
            elif method == 'svd':
                left, singular_values, right_transpose = np.linalg.svd(matrix, full_matrices=False)
                cutoff = max(matrix.shape) * np.finfo(singular_values.dtype).eps * singular_values[0]
                retained = singular_values > cutoff
                left_data = left[:self._data_size, retained].T
                operator = right_transpose[retained].T @ (left_data / singular_values[retained, None])
            else:
                transpose = matrix.T
                operator = np.linalg.solve(transpose @ matrix, transpose[:, :self._data_size])
            self._operators[key] = operator * row_scale
        return self._operators[key]

    def estimate(
        self, differences: ArrayLike, regularization: float = 0.0, *,
        weighted: bool = False, method: str = 'qr',
    ) -> np.ndarray:
        """从形状为 (..., M−1, L) 的无量纲观测求解残余时延。"""
        _check_regularization(regularization)
        observations = self._observations(differences)
        if method == 'analytic':
            if regularization != 0:
                raise ValueError('the analytic solution requires zero regularization')
            weights = self._frequency_ratios ** 2 if weighted else None
            solution = np.cumsum(np.average(observations, axis=-1, weights=weights), axis=-1)
        elif method in ('qr', 'svd', 'normal'):
            data = observations.swapaxes(-2, -1).reshape(observations.shape[:-2] + (self._data_size,))
            operator = self._data_operator(regularization, weighted, method)
            solution = (data / self._data_scale) @ operator.T
        else:
            raise ValueError(f'unknown method {method!r}')

        eta_s = np.zeros(solution.shape[:-1] + (self._observation_shape[0] + 1,))
        eta_s[..., 1:] = solution / self._phase_scale
        return eta_s

    def diagnostics(
        self, differences: ArrayLike, regularization: float, *, weighted: bool = False, seed: int = 0,
    ) -> dict[str, float | int]:
        """对单个观测矩阵比较不同求解方法并核验数据扰动界。"""
        _check_regularization(regularization)
        observations = self._observations(differences)
        if observations.ndim != 2:
            raise ValueError('diagnostics requires one observation matrix')

        matrix, row_scale = self._augmented_system(regularization, weighted)
        orthogonal, upper = np.linalg.qr(matrix, mode='reduced')
        data = observations.T.ravel() / self._data_scale
        penalty_zeros = np.zeros(self._penalty_matrix.shape[0])
        rhs = np.concatenate((row_scale * data, penalty_zeros))
        qr_solution = _back_substitute(upper, orthogonal.T @ rhs)
        svd_solution = self._data_operator(regularization, weighted, 'svd') @ data
        normal_solution = self._data_operator(regularization, weighted, 'normal') @ data

        singular_values = np.linalg.svd(matrix, compute_uv=False)
        cutoff = max(matrix.shape) * np.finfo(singular_values.dtype).eps * singular_values[0]
        results = {
            'effective_rank': int(np.count_nonzero(singular_values > cutoff)),
            'augmented_condition_number': float(singular_values[0] / singular_values[-1]),
            'normal_condition_number': float(np.linalg.cond(matrix.T @ matrix)),
            'qr_svd_relative_difference': float(
                np.linalg.norm(qr_solution - svd_solution) / max(1.0, np.linalg.norm(svd_solution))
            ),
            'normal_svd_relative_difference': float(
                np.linalg.norm(normal_solution - svd_solution) / max(1.0, np.linalg.norm(svd_solution))
            ),
        }
        for method, solution in (('qr', qr_solution), ('svd', svd_solution), ('normal', normal_solution)):
            residual = matrix @ solution - rhs
            results[f'{method}_data_residual_norm'] = float(np.linalg.norm(residual[:self._data_size]))
            results[f'{method}_residual_norm'] = float(np.linalg.norm(residual))
            results[f'{method}_objective'] = float(residual @ residual)

        # G 将归一化但未加权的观测扰动映射到 v。
        operator = _back_substitute(upper, orthogonal[:self._data_size].T * row_scale)
        _, operator_singular_values, directions = np.linalg.svd(operator, full_matrices=False)
        operator_norm = operator_singular_values[0]
        perturbation_norm = 1e-4 * max(1.0, np.linalg.norm(data))
        results['perturbation_operator_norm'] = float(operator_norm)
        results['perturbation_norm'] = float(perturbation_norm)
        random_direction = np.random.default_rng(seed).standard_normal(self._data_size)
        for name, direction in (('random', random_direction), ('leading', directions[0])):
            perturbation = perturbation_norm * direction / np.linalg.norm(direction)
            perturbed_rhs = np.concatenate((row_scale * (data + perturbation), penalty_zeros))
            perturbed_solution = _back_substitute(upper, orthogonal.T @ perturbed_rhs)
            bound = operator_norm * np.linalg.norm(perturbation)
            results[f'{name}_bound_ratio'] = float(np.linalg.norm(perturbed_solution - qr_solution) / bound)
        return results
