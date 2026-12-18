"""SIMPOD 的采样点在 Q = 4π sin(θ) / λ 上等距，角度参数均为 2θ（度）。"""
from __future__ import annotations

import math

import numpy as np


CU_KA = 1.5406


def scattering_q(two_theta: float, wavelength: float = CU_KA) -> float:
    return 4.0 * math.pi * math.sin(math.radians(two_theta / 2.0)) / wavelength


def q_grid(
    length: int, theta_min: float = 5.0, theta_max: float = 90.0, wavelength: float = CU_KA,
) -> np.ndarray:
    if length < 1 or not 0 <= theta_min < theta_max <= 180 or not 0 < wavelength < math.inf:
        raise ValueError("require positive length and wavelength, 0 <= 2theta_min < 2theta_max <= 180")
    return np.linspace(scattering_q(theta_min, wavelength), scattering_q(theta_max, wavelength), length)


def two_theta_grid(length: int, theta_min: float = 5.0, theta_max: float = 90.0) -> np.ndarray:
    q = q_grid(length, theta_min, theta_max)
    angles = 2.0 * np.rad2deg(np.arcsin(np.clip(q * CU_KA / (4.0 * math.pi), 0.0, 1.0)))
    # 端点回算的浮点误差不应被计入缺失角度。
    angles[0] = theta_min
    if length > 1:
        angles[-1] = theta_max
    return angles
