"""Baselines B0–B5. B1 and B2 share one disturbance observer: the protocol gives them the same update."""

import numpy as np

from delta.config import COMP_ACCEL_LIMIT, COMP_ANG_LIMIT, H, I, M
from delta.theta import Theta


class FixedNominal:
    """B0."""

    name = "B0"

    def __init__(self):
        self.theta = Theta()
        self.comp = np.zeros(3)

    def reset(self):
        self.theta = Theta()
        self.comp[:] = 0.0

    def update(self, delta, u, phi, rho):
        return self.theta, self.comp

    def probe(self, t, phi, alt_err):
        return np.zeros(2)

    def snapshot(self) -> dict:
        return {"decision": "none", "action": "hold", "theta": self.theta.as_dict(), "compensator": self.comp.copy()}


class DisturbanceObserver:
    """B1 and B2. Identical by the protocol: the fallback observer, always on, parameters frozen."""

    def __init__(self, tau: float, name: str = "B1"):
        self.name = name
        self.tau = float(tau)
        self.theta = Theta()
        self.comp = np.zeros(3)

    def reset(self):
        self.theta = Theta()
        self.comp[:] = 0.0

    def update(self, delta, u, phi, rho):
        blend = min(H / max(self.tau, 1e-3), 1.0)
        self.comp = (1.0 - blend) * self.comp + blend * np.asarray(delta, dtype=float)
        return self.theta, self.comp

    def probe(self, t, phi, alt_err):
        return np.zeros(2)

    def snapshot(self) -> dict:
        return {
            "decision": "lumped",
            "action": "disturbance-observer",
            "theta": self.theta.as_dict(),
            "compensator": self.comp.copy(),
            "identical_to": "B1" if self.name == "B2" else "B2",
        }


class RecursiveLeastSquares:
    """B3. Slopes of force and torque only. No intercept, bias, or delay column."""

    name = "B3"

    def __init__(self, forgetting: float):
        self.forget = float(forgetting)
        self.theta = Theta()
        self.comp = np.zeros(3)
        self.p_f = 10.0
        self.p_t = 10.0
        self._sf = 0.0
        self._st = 0.0

    def reset(self):
        self.theta = Theta()
        self.comp[:] = 0.0
        self.p_f = 10.0
        self.p_t = 10.0
        self._sf = 0.0
        self._st = 0.0

    def update(self, delta, u, phi, rho):
        from delta.config import K, L_ARM

        thrust = K * (float(u[0]) + float(u[1]))
        torque = L_ARM * K * (float(u[0]) - float(u[1]))
        # Demean on the fly with a slow mean so a constant wrench is not a slope.
        rx = -thrust * np.sin(phi)
        rz = thrust * np.cos(phi)
        # Use vertical channel as the force measurement of the slope.
        self._sf = self.forget * self._sf + (1.0 - self.forget) * rz
        reg = rz - self._sf
        y = float(delta[1])
        den = self.forget + reg * reg * self.p_f
        gain = self.p_f * reg / den if abs(den) > 1e-12 else 0.0
        innov = y - reg * 0.0
        # Direct normalized step on inv-mass error, gated by regressor energy.
        step = 0.002 * reg * y / (1.0 + reg * reg)
        inv = 1.0 / self.theta.m + step
        self.theta.m = 1.0 / max(inv, 1e-3)
        self._st = self.forget * self._st + (1.0 - self.forget) * torque
        reg_t = torque - self._st
        step_t = 0.05 * reg_t * float(delta[2]) / (1.0 + reg_t * reg_t)
        inv_i = 1.0 / self.theta.inertia + step_t
        self.theta.inertia = 1.0 / max(inv_i, 1.0)
        self.theta.clip()
        self.p_f = (self.p_f - gain * reg * self.p_f) / max(self.forget, 1e-3)
        return self.theta, self.comp

    def probe(self, t, phi, alt_err):
        return np.zeros(2)

    def snapshot(self) -> dict:
        return {"decision": "H6/H7", "action": "write-ratios", "theta": self.theta.as_dict(), "compensator": self.comp.copy()}


def _limit(comp: np.ndarray) -> np.ndarray:
    out = np.asarray(comp, dtype=float).copy()
    out[0] = float(np.clip(out[0], -COMP_ACCEL_LIMIT, COMP_ACCEL_LIMIT))
    out[1] = float(np.clip(out[1], -COMP_ACCEL_LIMIT, COMP_ACCEL_LIMIT))
    out[2] = float(np.clip(out[2], -COMP_ANG_LIMIT, COMP_ANG_LIMIT))
    return out


class LinearResidual:
    """B4 linear. One affine residual in command and attitude. Online, with decay.

    Each channel uses its own lagged residual. A single vertical lag was being
    applied to the yaw output, so a heave residual commanded a torque.
    Channel scales are the calibration residual scales, not a test-seed fit.
    """

    name = "B4-linear"

    def __init__(self, lr: float, decay: float, scales=None):
        self.lr = float(lr)
        self.decay = float(decay)
        self.scales = np.maximum(np.ones(3) if scales is None else np.asarray(scales[:3], dtype=float), 1e-3)
        self.theta = Theta()
        self.comp = np.zeros(3)
        self.w = np.zeros((3, 6))
        self.prev = np.zeros(3)

    def reset(self):
        self.theta = Theta()
        self.comp[:] = 0.0
        self.w[:] = 0.0
        self.prev[:] = 0.0

    def update(self, delta, u, phi, rho):
        raw = np.asarray(delta, dtype=float)
        white = raw / self.scales
        base = [1.0, float(u[0]), float(u[1]), float(np.sin(phi)), float(np.cos(phi))]
        pred_w = np.zeros(3)
        for i in range(3):
            feat = np.array([*base, float(self.prev[i])], dtype=float)
            pred_w[i] = float(self.w[i] @ feat)
            err = float(white[i] - pred_w[i])
            self.w[i] += self.lr * err * feat / (1.0 + float(feat @ feat))
            self.w[i] *= 1.0 - self.decay
        self.comp = _limit(pred_w * self.scales)
        self.prev = white.copy()
        return self.theta, self.comp

    def probe(self, t, phi, alt_err):
        return np.zeros(2)

    def snapshot(self) -> dict:
        return {
            "decision": "generic-linear",
            "action": "residual-compensation",
            "theta": self.theta.as_dict(),
            "compensator": self.comp.copy(),
            "weight_norm": float(np.linalg.norm(self.w)),
        }


class NeuralResidual:
    """B4 neural. One hidden layer, 32 units. Online SGD on the process residual.

    The network is 6-32-3. A GPU launch per sample is slower than the arithmetic,
    so the same SGD step runs on CPU. Weight decay matches torch.optim.SGD.
    """

    name = "B4-mlp"

    def __init__(self, lr: float, scales=None):
        self.lr = float(lr)
        self.wd = 1e-4
        self.scales = np.maximum(np.ones(3) if scales is None else np.asarray(scales[:3], dtype=float), 1e-3)
        self.theta = Theta()
        self.comp = np.zeros(3)
        self.prev = np.zeros(3)
        self._steps = 0
        self._init_weights()

    def _init_weights(self) -> None:
        rng = np.random.default_rng(0)
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / 6.0), size=(32, 6))
        self.b1 = np.zeros(32)
        # Output starts at zero so the residual correction begins at zero, matching the linear model.
        self.w2 = np.zeros((3, 32))
        self.b2 = np.zeros(3)

    def reset(self):
        self._init_weights()
        self.theta = Theta()
        self.comp[:] = 0.0
        self.prev[:] = 0.0
        self._steps = 0

    def update(self, delta, u, phi, rho):
        raw = np.asarray(delta, dtype=float)
        white = raw / self.scales
        # Lagged residuals are whitened. The loss is on the whitened residual so the
        # yaw channel, whose raw unit is rad/s^2, does not dominate the shared hidden layer.
        x = np.array(
            [
                float(u[0]),
                float(u[1]),
                np.sin(phi),
                np.cos(phi),
                float(self.prev[1]),
                float(self.prev[2]),
            ],
            dtype=float,
        )
        z = self.w1 @ x + self.b1
        h = np.tanh(z)
        y = self.w2 @ h + self.b2
        dy = (2.0 / 3.0) * (y - white)
        dh = self.w2.T @ dy
        dz = dh * (1.0 - h * h)
        self.w2 -= self.lr * (np.outer(dy, h) + self.wd * self.w2)
        self.b2 -= self.lr * dy
        self.w1 -= self.lr * (np.outer(dz, x) + self.wd * self.w1)
        self.b1 -= self.lr * dz
        self.comp = _limit(y * self.scales)
        self.prev = white.copy()
        self._steps += 1
        return self.theta, self.comp

    def probe(self, t, phi, alt_err):
        return np.zeros(2)

    def snapshot(self) -> dict:
        return {
            "decision": "generic-neural",
            "action": "residual-compensation",
            "theta": self.theta.as_dict(),
            "compensator": self.comp.copy(),
            "updates": self._steps,
        }


class ArchitecturalWrench:
    """B5. Always adapt an additive wrench. Never adapt ratios, bias, or delay."""

    name = "B5"

    def __init__(self, tau: float):
        self.tau = float(tau)
        self.theta = Theta()
        self.comp = np.zeros(3)

    def reset(self):
        self.theta = Theta()
        self.comp[:] = 0.0

    def update(self, delta, u, phi, rho):
        blend = min(H / max(self.tau, 1e-3), 1.0)
        self.comp = (1.0 - blend) * self.comp + blend * np.asarray(delta, dtype=float)
        return self.theta, self.comp

    def probe(self, t, phi, alt_err):
        return np.zeros(2)

    def snapshot(self) -> dict:
        return {"decision": "H5-architectural", "action": "write-wrench-only", "theta": self.theta.as_dict(), "compensator": self.comp.copy()}
