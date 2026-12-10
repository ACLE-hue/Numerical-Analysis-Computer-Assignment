"""从公开快拍提取名义补偿后的相邻相位差。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Observations:
    """主值相位与无量纲时延差观测，轴顺序为相邻阵元对、线谱。"""

    phase_rad: np.ndarray
    differences: np.ndarray


def observe(
    z: np.ndarray, frequencies_hz: ArrayLike, tau_nominal_s: ArrayLike, reference_frequency_hz: float,
) -> Observations:
    """名义补偿后先对复互相关取快拍均值，再取相角并换算尺度。"""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    nominal_phase = 2 * np.pi * np.asarray(tau_nominal_s, dtype=float)[:, None] * frequencies
    corrected = z * np.exp(1j * nominal_phase)[:, :, None]
    correlations = np.mean(corrected[1:] * corrected[:-1].conj(), axis=-1)
    phase_rad = np.angle(correlations)
    differences = -phase_rad * (reference_frequency_hz / frequencies)
    return Observations(phase_rad, differences)
