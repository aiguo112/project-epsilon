"""Fixed figure-eight. Identical for every controller."""

from dataclasses import dataclass

import numpy as np

from delta.config import G


@dataclass(frozen=True)
class Reference:
    x: float
    z: float
    vx: float
    vz: float
    ax: float
    az: float
    phi: float


def figure_eight(t: float) -> Reference:
    omega = 1.15
    ax_amp = 0.55
    az_amp = 0.16
    z0 = 1.0
    x = ax_amp * np.sin(omega * t)
    z = z0 + az_amp * np.sin(2.0 * omega * t)
    vx = ax_amp * omega * np.cos(omega * t)
    vz = az_amp * 2.0 * omega * np.cos(2.0 * omega * t)
    ax = -ax_amp * omega**2 * np.sin(omega * t)
    az = -az_amp * 4.0 * omega**2 * np.sin(2.0 * omega * t)
    # Pitch the acceleration requires. A zero reference made |pitch| exceed 3° on a perfect track.
    phi = float(np.arctan2(-ax, az + G))
    return Reference(float(x), float(z), float(vx), float(vz), float(ax), float(az), phi)


def hover_at(x: float, z: float) -> Reference:
    return Reference(float(x), float(z), 0.0, 0.0, 0.0, 0.0, 0.0)


def initial_state(t: float = 0.0) -> np.ndarray:
    ref = figure_eight(t)
    return np.array([ref.x, ref.z, 0.0, ref.vx, ref.vz, 0.0], dtype=float)
