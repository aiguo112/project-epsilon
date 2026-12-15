"""Planar quadrotor Newton–Euler dynamics. RK4 is the declared integrator."""

import numpy as np

from delta.config import G, H


def wrap(phi: float) -> float:
    return float((phi + np.pi) % (2.0 * np.pi) - np.pi)


def derivatives(x: np.ndarray, thrust: float, torque: float, mass: float, inertia: float, wrench: np.ndarray) -> np.ndarray:
    phi = x[2]
    vx, vz, w = x[3], x[4], x[5]
    ax = -(thrust / mass) * np.sin(phi) + wrench[0] / mass
    az = (thrust / mass) * np.cos(phi) - G + wrench[1] / mass
    aw = torque / inertia + wrench[2] / inertia
    return np.array([vx, vz, w, ax, az, aw], dtype=float)


def rk4_step(x: np.ndarray, thrust: float, torque: float, mass: float, inertia: float, wrench: np.ndarray, h: float = H) -> np.ndarray:
    w = np.asarray(wrench, dtype=float)
    k1 = derivatives(x, thrust, torque, mass, inertia, w)
    k2 = derivatives(x + 0.5 * h * k1, thrust, torque, mass, inertia, w)
    k3 = derivatives(x + 0.5 * h * k2, thrust, torque, mass, inertia, w)
    k4 = derivatives(x + h * k3, thrust, torque, mass, inertia, w)
    nxt = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    nxt[2] = wrap(nxt[2])
    return nxt


def nominal_accel(phi: float, u: np.ndarray, mass: float, inertia: float, alpha, k_motor: float, arm: float) -> np.ndarray:
    """Acceleration the nominal map predicts from an observed pitch and a command.

    This is not a second integration of the predictor state. Callers subtract it
    from an acceleration estimated from measured velocity.
    """
    a1, a2 = float(alpha[0]), float(alpha[1])
    t1 = a1 * k_motor * float(u[0])
    t2 = a2 * k_motor * float(u[1])
    thrust = t1 + t2
    torque = arm * (t1 - t2)
    ax = -(thrust / mass) * np.sin(phi)
    az = (thrust / mass) * np.cos(phi) - G
    aw = torque / inertia
    return np.array([ax, az, aw], dtype=float)
