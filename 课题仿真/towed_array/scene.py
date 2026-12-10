"""等长弓形阵几何与窄带复快拍生成。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Geometry:
    positions_m: np.ndarray
    nominal_positions_m: np.ndarray
    tau_s: np.ndarray
    tau_nominal_s: np.ndarray
    eta_s: np.ndarray
    sound_speed_m_s: float


@dataclass(frozen=True)
class Snapshots:
    """公开快拍及评价用真值分量，轴顺序为阵元、线谱、快拍。"""

    z: np.ndarray
    primary: np.ndarray
    noise: np.ndarray
    secondary: np.ndarray


def _relative_delays(positions_m: np.ndarray, direction_deg: float, sound_speed_m_s: float) -> np.ndarray:
    theta = np.deg2rad(direction_deg)
    source_direction = np.array([np.cos(theta), np.sin(theta)])
    return -(positions_m - positions_m[0]) @ source_direction / sound_speed_m_s


def _nominal_positions(sensor_count: int, spacing_m: float) -> np.ndarray:
    return np.column_stack((np.arange(sensor_count) * spacing_m, np.zeros(sensor_count)))


def geometry_from_positions(
    positions_m: ArrayLike, spacing_m: float, sound_speed_m_s: float, direction_deg: float,
) -> Geometry:
    """从给定二维坐标计算相对第 0 阵元的实际、名义和残余时延。"""
    positions = np.array(positions_m, dtype=float, copy=True)
    nominal = _nominal_positions(len(positions), spacing_m)
    tau = _relative_delays(positions, direction_deg, sound_speed_m_s)
    tau_nominal = _relative_delays(nominal, direction_deg, sound_speed_m_s)
    return Geometry(positions, nominal, tau, tau_nominal, tau - tau_nominal, float(sound_speed_m_s))


def geometry(
    sensor_count: int, spacing_m: float, sound_speed_m_s: float, direction_deg: float, bend_angle_deg: float,
) -> Geometry:
    """按余弦分布的段切线角和等长阵段生成弓形坐标。"""
    if bend_angle_deg == 0:
        positions = _nominal_positions(sensor_count, spacing_m)
    else:
        segment_count = sensor_count - 1
        segment_angles = np.deg2rad(bend_angle_deg) * np.cos(
            np.pi * (np.arange(segment_count) + 0.5) / segment_count
        )
        segments_m = spacing_m * np.column_stack((np.cos(segment_angles), np.sin(segment_angles)))
        positions = np.vstack(([0, 0], np.cumsum(segments_m, axis=0)))
    return geometry_from_positions(positions, spacing_m, sound_speed_m_s, direction_deg)


def simulate(
    geometry: Geometry,
    frequencies_hz: ArrayLike,
    snapshots: int,
    snr_db: ArrayLike,
    rng: np.random.Generator,
    *,
    noiseless: bool = False,
    secondary_amplitude: float = 0.0,
    secondary_direction_deg: float = 120.0,
    secondary_delay_s: float = 0.003,
) -> Snapshots:
    """生成单位功率主路径、可选同源第二路径和各频率独立复噪声。"""
    angular_frequencies = 2 * np.pi * np.asarray(frequencies_hz, dtype=float)
    source = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(len(angular_frequencies), snapshots)))
    primary_phase = -geometry.tau_s[:, None] * angular_frequencies
    primary = np.exp(1j * primary_phase)[:, :, None] * source

    if secondary_amplitude == 0:
        secondary = np.zeros_like(primary)
    else:
        secondary_tau = _relative_delays(geometry.positions_m, secondary_direction_deg, geometry.sound_speed_m_s)
        secondary_phase = -(secondary_tau[:, None] + secondary_delay_s) * angular_frequencies
        secondary = secondary_amplitude * np.exp(1j * secondary_phase)[:, :, None] * source

    if noiseless:
        noise = np.zeros_like(primary)
    else:
        snr = np.broadcast_to(np.asarray(snr_db, dtype=float), angular_frequencies.shape)
        component_scale = np.sqrt(10 ** (-snr / 10) / 2)
        noise = (rng.standard_normal(primary.shape) + 1j * rng.standard_normal(primary.shape))
        noise *= component_scale[None, :, None]
    return Snapshots(z=primary + noise + secondary, primary=primary, noise=noise, secondary=secondary)
