"""Structured parameter vector written by adaptation. Not a ground-truth record."""

from dataclasses import dataclass

import numpy as np

from delta.config import I, M, THETA_I_MAX, THETA_I_MIN, THETA_M_MAX, THETA_M_MIN


@dataclass
class Theta:
    m: float = M
    inertia: float = I
    alpha1: float = 1.0
    alpha2: float = 1.0
    bias: np.ndarray | None = None
    sensor_delay: int = 0
    act_delay: int = 0

    def __post_init__(self) -> None:
        if self.bias is None:
            self.bias = np.zeros(6)
        else:
            self.bias = np.asarray(self.bias, dtype=float).copy()

    def copy(self) -> "Theta":
        return Theta(self.m, self.inertia, self.alpha1, self.alpha2, self.bias.copy(), self.sensor_delay, self.act_delay)

    def clip(self) -> None:
        self.m = float(np.clip(self.m, THETA_M_MIN, THETA_M_MAX))
        self.inertia = float(np.clip(self.inertia, THETA_I_MIN, THETA_I_MAX))
        self.alpha1 = float(np.clip(self.alpha1, 0.3, 1.25))
        self.alpha2 = float(np.clip(self.alpha2, 0.3, 1.25))
        self.sensor_delay = int(np.clip(self.sensor_delay, 0, 5))
        self.act_delay = int(np.clip(self.act_delay, 0, 5))

    def ratio_force(self) -> float:
        return 0.5 * (self.alpha1 + self.alpha2) / self.m

    def ratio_torque(self) -> float:
        return 0.5 * (self.alpha1 + self.alpha2) / self.inertia

    def as_dict(self) -> dict:
        return {
            "m": self.m,
            "I": self.inertia,
            "alpha1": self.alpha1,
            "alpha2": self.alpha2,
            "force_ratio": self.ratio_force(),
            "torque_ratio": self.ratio_torque(),
            "bias_x": float(self.bias[0]),
            "bias_z": float(self.bias[1]),
            "bias_pitch": float(self.bias[2]),
            "sensor_delay": self.sensor_delay,
            "act_delay": self.act_delay,
        }
