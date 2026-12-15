"""Analytical plant. step() returns the observation only.

hidden() is the evaluation record. Controllers in this package must not call it.
"""

from collections import deque

import numpy as np

from delta.config import (
    ALPHA_ASYM,
    ALPHA_SHARED,
    BIAS_PITCH,
    BIAS_POS,
    DELAY_SAMPLES,
    G,
    H,
    I,
    K,
    L_ARM,
    LAG_TAU,
    M,
    MASS_SCALE,
    NOISE_STD,
    U_MAX,
    U_MIN,
    WRENCH_Z_FRACTION,
)
from delta.dynamics import rk4_step


class Plant:
    def __init__(self, seed: int, noise_std: np.ndarray | None = None):
        self.rng = np.random.default_rng(int(seed))
        self.noise_std = np.asarray(NOISE_STD if noise_std is None else noise_std, dtype=float)
        self.x = np.zeros(6)
        self.m = float(M)
        self.inertia = float(I)
        self.alpha = np.ones(2)
        self.wrench = np.zeros(3)
        self.bias = np.zeros(6)
        self.sensor_delay = 0
        self.act_delay = 0
        self.tau_m = 0.0
        self.colored = False
        self._color = np.zeros(6)
        self._motors = np.full(2, 0.5 * K)
        self._u_hist: deque[np.ndarray] = deque(maxlen=16)
        self._x_hist: deque[np.ndarray] = deque(maxlen=16)
        for _ in range(16):
            self._u_hist.append(np.full(2, 0.5))
            self._x_hist.append(np.zeros(6))

    def set_state(self, x0: np.ndarray) -> None:
        self.x = np.asarray(x0, dtype=float).copy()
        self._x_hist.clear()
        for _ in range(16):
            self._x_hist.append(self.x.copy())

    def apply_condition(self, code: str, scale: float = 1.0) -> None:
        """Plant-side injections. Each cause has its own parameter path."""
        self.m = float(M)
        self.inertia = float(I)
        self.alpha[:] = 1.0
        self.wrench[:] = 0.0
        self.bias[:] = 0.0
        self.sensor_delay = 0
        self.act_delay = 0
        self.tau_m = 0.0
        self.colored = False
        self._color[:] = 0.0
        s = float(scale)
        if code in ("C0", "C1", "S1B"):
            return
        if code == "C2":
            self.bias[0] = BIAS_POS * s
            self.bias[1] = BIAS_POS * s
            self.bias[2] = BIAS_PITCH * s
        elif code == "C3":
            self.sensor_delay = int(DELAY_SAMPLES)
        elif code == "C4":
            self.act_delay = int(DELAY_SAMPLES)
        elif code == "C5":
            self.tau_m = float(LAG_TAU)
        elif code == "C6":
            self.wrench[1] = s * WRENCH_Z_FRACTION * M * G
        elif code == "C7":
            self.alpha[:] = ALPHA_SHARED
        elif code == "C8":
            self.m = M * MASS_SCALE
        elif code == "C9":
            self.alpha[0] = ALPHA_ASYM
            self.alpha[1] = 1.0
        elif code == "C10":
            self.colored = True
        elif code == "S1A":
            self.wrench[1] = WRENCH_Z_FRACTION * M * G
        else:
            raise KeyError(code)

    def hidden(self) -> dict:
        return {
            "x": self.x.copy(),
            "m": float(self.m),
            "I": float(self.inertia),
            "alpha": self.alpha.copy(),
            "wrench": self.wrench.copy(),
            "bias": self.bias.copy(),
            "sensor_delay": int(self.sensor_delay),
            "act_delay": int(self.act_delay),
            "tau_m": float(self.tau_m),
        }

    def step(self, u: np.ndarray) -> np.ndarray:
        command = np.clip(np.asarray(u, dtype=float), U_MIN, U_MAX)
        self._u_hist.append(command.copy())
        delayed = self._u_hist[-(1 + self.act_delay)]
        target = self.alpha * K * delayed
        if self.tau_m > 1e-8:
            blend = min(H / self.tau_m, 1.0)
            self._motors = (1.0 - blend) * self._motors + blend * target
            thrust_i = self._motors
        else:
            thrust_i = target
            self._motors = target
        thrust = float(thrust_i[0] + thrust_i[1])
        torque = float(L_ARM * (thrust_i[0] - thrust_i[1]))
        self.x = rk4_step(self.x, thrust, torque, self.m, self.inertia, self.wrench, H)
        self._x_hist.append(self.x.copy())
        return self.observe()

    def observe(self) -> np.ndarray:
        sensed = self._x_hist[-(1 + self.sensor_delay)]
        noise = self.rng.normal(0.0, self.noise_std)
        if self.colored:
            self._color = 0.95 * self._color + noise
            noise = self._color
        return sensed + self.bias + noise
