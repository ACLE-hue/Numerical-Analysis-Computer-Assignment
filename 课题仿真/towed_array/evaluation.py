"""用真值时延与独立快拍分量评价补偿。"""

import numpy as np
from numpy.typing import ArrayLike

from .scene import Geometry, Snapshots


def delay_rmse_us(eta_hat_s: ArrayLike, eta_s: ArrayLike) -> float | np.ndarray:
    """沿最后一轴的全部阵元计算时延 RMSE，单位为微秒。"""
    error_s = np.asarray(eta_hat_s, dtype=float) - np.asarray(eta_s, dtype=float)
    rmse_us = 1e6 * np.sqrt(np.mean(error_s**2, axis=-1))
    return float(rmse_us) if rmse_us.ndim == 0 else rmse_us


def coherent_loss_db(eta_hat_s: ArrayLike, eta_s: ArrayLike, frequencies_hz: ArrayLike) -> float | np.ndarray:
    """按线谱先计算损失的 dB 值，再对线谱取平均。"""
    error_s = np.asarray(eta_hat_s, dtype=float) - np.asarray(eta_s, dtype=float)
    residual_phases = 2 * np.pi * error_s[..., :, None] * np.asarray(frequencies_hz, dtype=float)
    relative_power = np.abs(np.mean(np.exp(1j * residual_phases), axis=-2)) ** 2
    with np.errstate(divide="ignore"):
        loss_db = np.mean(-10 * np.log10(np.minimum(relative_power, 1)), axis=-1)
    return float(loss_db) if loss_db.ndim == 0 else loss_db


def evaluate(
    snapshots: Snapshots, geometry: Geometry, frequencies_hz: ArrayLike, eta_hat_s: ArrayLike,
) -> dict[str, float | None]:
    """同一补偿分别作用于主路径和合成干扰，再计算各线谱输出 SINR。"""
    compensation_s = geometry.tau_nominal_s + np.asarray(eta_hat_s, dtype=float)
    compensation_phase = 2 * np.pi * compensation_s[:, None] * np.asarray(frequencies_hz, dtype=float)
    correction = np.exp(1j * compensation_phase)[:, :, None]
    primary = np.mean(snapshots.primary * correction, axis=0)
    nuisance = np.mean((snapshots.noise + snapshots.secondary) * correction, axis=0)
    primary_power = np.mean(np.abs(primary) ** 2, axis=-1)
    nuisance_power = np.mean(np.abs(nuisance) ** 2, axis=-1)
    output_sinr = None
    if np.all(nuisance_power > 0):
        with np.errstate(divide="ignore"):
            output_sinr = float(np.mean(10 * np.log10(primary_power / nuisance_power)))
    return {
        "delay_rmse_us": delay_rmse_us(eta_hat_s, geometry.eta_s),
        "coherent_loss_db": coherent_loss_db(eta_hat_s, geometry.eta_s, frequencies_hz),
        "output_sinr_db": output_sinr,
    }
