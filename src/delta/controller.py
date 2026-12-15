"""Cascaded position and attitude PD. Same gains for every method."""

from dataclasses import dataclass

import numpy as np

from delta.config import G, H, K, L_ARM, U_MAX, U_MIN
from delta.reference import Reference
from delta.theta import Theta


@dataclass
class Gains:
    kp_x: float = 6.0
    kd_x: float = 4.0
    kp_z: float = 6.0
    kd_z: float = 4.0
    kp_phi: float = 48.0
    kd_phi: float = 10.0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class CascadeController:
    def __init__(self, gains: Gains | None = None):
        self.gains = gains or Gains()
        self.phi_prev = 0.0
        self.ready = False

    def reset(self, y: np.ndarray) -> None:
        self.phi_prev = float(y[2])
        self.ready = True

    def command(self, y: np.ndarray, ref: Reference, theta: Theta, comp: np.ndarray, probe: np.ndarray) -> tuple[np.ndarray, dict]:
        yc = y - theta.bias
        if not self.ready:
            self.reset(yc)
        px, pz, phi = float(yc[0]), float(yc[1]), float(yc[2])
        vx, vz, w = float(yc[3]), float(yc[4]), float(yc[5])
        g = self.gains
        a_x = ref.ax + g.kp_x * (ref.x - px) + g.kd_x * (ref.vx - vx) - float(comp[0])
        a_z = ref.az + g.kp_z * (ref.z - pz) + g.kd_z * (ref.vz - vz) - float(comp[1])
        phi_des = float(np.clip(np.arctan2(-a_x, a_z + G), -0.5, 0.5))
        w_des = float(np.clip((phi_des - self.phi_prev) / H, -3.0, 3.0))
        self.phi_prev = phi_des
        ang = g.kp_phi * (phi_des - phi) + g.kd_phi * (w_des - w) - float(comp[2])
        ang = float(np.clip(ang, -80.0, 80.0))
        cos_phi = max(np.cos(phi), 0.35)
        # Physical thrust and torque. Effectiveness is applied only in the allocation.
        thrust = (a_z + G) * theta.m / cos_phi
        thrust = float(np.clip(thrust, 0.05 * K, 1.9 * K))
        torque = ang * theta.inertia
        torque = float(np.clip(torque, -0.45 * L_ARM * K, 0.45 * L_ARM * K))
        p = 0.5 * (thrust / K + torque / (L_ARM * K))
        q = 0.5 * (thrust / K - torque / (L_ARM * K))
        u1 = float(np.clip(p / max(theta.alpha1, 0.3), U_MIN, U_MAX))
        u2 = float(np.clip(q / max(theta.alpha2, 0.3), U_MIN, U_MAX))
        u1 = float(np.clip(u1 + probe[0] + probe[1], U_MIN, U_MAX))
        u2 = float(np.clip(u2 + probe[0] - probe[1], U_MIN, U_MAX))
        info = {"thrust": thrust, "torque": torque, "phi_des": phi_des, "a_x": a_x, "a_z": a_z}
        return np.array([u1, u2], dtype=float), info
