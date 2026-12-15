"""Oracle matched write. This module is not imported by src/delta."""

import numpy as np

from delta.theta import Theta


def matched_write(hidden: dict) -> tuple[Theta, np.ndarray]:
    theta = Theta()
    theta.m = float(hidden["m"])
    theta.inertia = float(hidden["I"])
    theta.alpha1 = float(hidden["alpha"][0])
    theta.alpha2 = float(hidden["alpha"][1])
    theta.bias = np.asarray(hidden["bias"], dtype=float).copy()
    theta.sensor_delay = int(hidden["sensor_delay"])
    theta.act_delay = int(hidden["act_delay"])
    theta.clip()
    comp = np.array(
        [
            hidden["wrench"][0] / hidden["m"],
            hidden["wrench"][1] / hidden["m"],
            hidden["wrench"][2] / max(hidden["I"], 1e-9),
        ],
        dtype=float,
    )
    return theta, comp
