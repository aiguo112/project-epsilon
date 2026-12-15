"""Residuals from measured transitions.

Acceleration is the filtered difference of measured velocity, not a second
rollout of the nominal model. The measurement residual is the observer
innovation before the correction is applied.
"""

import numpy as np

from delta.config import H, K, L_ARM, OBS_ACCEL_TAU, OBS_GAIN
from delta.dynamics import nominal_accel, rk4_step, wrap
from delta.theta import Theta


class ResidualEstimator:
    def __init__(self):
        self.xhat: np.ndarray | None = None
        self.y_prev: np.ndarray | None = None
        self.u_prev = np.full(2, 0.5)
        self.a_meas = np.zeros(3)
        self.a_nom = np.zeros(3)
        self.rho = np.zeros(6)
        self.delta = np.zeros(3)
        self.r = np.zeros(6)
        self._beta = H / OBS_ACCEL_TAU

    def reset(self, y: np.ndarray) -> None:
        self.xhat = y.copy()
        self.y_prev = y.copy()
        self.u_prev = np.full(2, 0.5)
        self.a_meas[:] = 0.0
        self.a_nom[:] = 0.0
        self.rho[:] = 0.0
        self.delta[:] = 0.0
        self.r[:] = 0.0

    def step(self, y: np.ndarray, u: np.ndarray, theta: Theta) -> None:
        if self.xhat is None or self.y_prev is None:
            self.reset(y)
            return
        thrust_i_1 = theta.alpha1 * K * float(self.u_prev[0])
        thrust_i_2 = theta.alpha2 * K * float(self.u_prev[1])
        thrust = thrust_i_1 + thrust_i_2
        torque = L_ARM * (thrust_i_1 - thrust_i_2)
        x_pred = rk4_step(self.xhat, thrust, torque, theta.m, theta.inertia, np.zeros(3), H)
        self.rho = y - x_pred
        self.rho[2] = wrap(float(self.rho[2]))
        y_fused = rk4_step(self.y_prev, thrust, torque, theta.m, theta.inertia, np.zeros(3), H)
        self.r = y - y_fused
        self.r[2] = wrap(float(self.r[2]))
        a_raw = (y[3:6] - self.y_prev[3:6]) / H
        a_nom_raw = nominal_accel(float(self.y_prev[2]), self.u_prev, theta.m, theta.inertia, (theta.alpha1, theta.alpha2), K, L_ARM)
        b = self._beta
        self.a_meas = (1.0 - b) * self.a_meas + b * a_raw
        self.a_nom = (1.0 - b) * self.a_nom + b * a_nom_raw
        self.delta = self.a_meas - self.a_nom
        self.xhat = x_pred + OBS_GAIN * self.rho
        self.xhat[2] = (self.xhat[2] + np.pi) % (2.0 * np.pi) - np.pi
        self.y_prev = y.copy()
        self.u_prev = np.asarray(u, dtype=float).copy()


def channel_vector(delta: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Acceleration residual plus the position and pitch innovations."""
    return np.array(
        [delta[0], delta[1], delta[2], rho[0], rho[1], rho[2]],
        dtype=float,
    )
