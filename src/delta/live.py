"""Interactive flight. The view may read the plant record. The policy never does."""

from collections import deque

import numpy as np

from delta.baselines import (
    ArchitecturalWrench,
    DisturbanceObserver,
    FixedNominal,
    LinearResidual,
    NeuralResidual,
    RecursiveLeastSquares,
)
from delta.config import H, I, M, NOISE_STD
from delta.controller import CascadeController, Gains
from delta.estimator import ResidualEstimator
from delta.plant import Plant
from delta.policy import DeltaPolicy
from delta.reference import figure_eight, hover_at, initial_state
from delta.theta import Theta


def make_agent(mode: str, calib: dict):
    if mode == "delta":
        return DeltaPolicy(calib, probe=True)
    if mode == "b0":
        return FixedNominal()
    if mode in ("b1", "b2"):
        return DisturbanceObserver(float(calib["tau_dob"]), name=mode.upper())
    if mode == "b3":
        return RecursiveLeastSquares(float(calib["b3_forget"]))
    scales = calib.get("scales", (1.0, 1.0, 1.0))
    if mode == "b4_linear":
        return LinearResidual(float(calib["b4_lr"]), float(calib["b4_decay"]), scales=scales)
    if mode == "b4_mlp":
        return NeuralResidual(float(calib["b4_mlp_lr"]), scales=scales)
    if mode == "b5":
        return ArchitecturalWrench(float(calib["tau_dob"]))
    if mode == "b6":
        return FixedNominal()
    raise KeyError(mode)


class Flight:
    def __init__(self, mode: str, seed: int, calib: dict, gains: Gains, oracle=None):
        self.mode = mode
        self.seed = int(seed)
        self.calib = calib
        self.gains = gains
        self.oracle = oracle
        self.backend = "analytical"
        self.reference_mode = "figure8"
        self.start_at_rest = False
        self.target = (0.0, 1.0)
        self.schedule = None
        self.wind_x = 0.0
        self.wind_z = 0.0
        self.torque = 0.0
        self.payload = float(M)
        self.motor = 1.0
        self.bias = 0.0
        self.noise_scale = 1.0
        self.sensor_delay = 0
        self.act_delay = 0
        self.history: dict[str, deque] = {
            "t": deque(maxlen=2500),
            "x": deque(maxlen=2500),
            "z": deque(maxlen=2500),
            "phi": deque(maxlen=2500),
            "rx": deque(maxlen=2500),
            "rz": deque(maxlen=2500),
            "pos_err": deque(maxlen=2500),
            "pitch_err": deque(maxlen=2500),
            "pred_err": deque(maxlen=2500),
            "effort": deque(maxlen=2500),
            "u1": deque(maxlen=2500),
            "u2": deque(maxlen=2500),
            "thrust": deque(maxlen=2500),
            "action": deque(maxlen=2500),
            "pred_x": deque(maxlen=2500),
            "pred_z": deque(maxlen=2500),
            "pred_phi": deque(maxlen=2500),
            "obs_x": deque(maxlen=2500),
            "obs_z": deque(maxlen=2500),
            "obs_phi": deque(maxlen=2500),
            "res_x": deque(maxlen=2500),
            "res_z": deque(maxlen=2500),
            "res_phi": deque(maxlen=2500),
            "comp_x": deque(maxlen=2500),
            "comp_z": deque(maxlen=2500),
            "comp_phi": deque(maxlen=2500),
            "decision": deque(maxlen=2500),
        }
        self.diverged = False
        self.events = 0
        self.recover_t = None
        self._recover_run = 0
        self._disturbance_time = 0.0
        self.t = 0.0
        self.last_comp = np.zeros(3)
        self.events_log = []
        self._last_logged = None
        self.sat_steps = 0
        self.steps = 0
        self._build()

    def _build(self) -> None:
        if self.backend == "mujoco":
            from delta.mujoco_plant import MujocoPlant

            self.plant = MujocoPlant(self.seed)
        else:
            self.plant = Plant(self.seed)
        if self.start_at_rest and self.reference_mode == "point":
            self.plant.set_state(np.array([self.target[0], self.target[1], 0.0, 0.0, 0.0, 0.0]))
        else:
            self.plant.set_state(initial_state(0.0))
        self.y = self.plant.observe()
        self.control = CascadeController(self.gains)
        self.control.reset(self.y)
        self.est = ResidualEstimator()
        self.est.reset(self.y)
        self.agent = make_agent(self.mode, self.calib)
        if hasattr(self.agent, "reset"):
            self.agent.reset()
        if self.mode == "delta":
            self.agent.phases = np.random.default_rng(50_000 + self.seed).uniform(0.0, 2.0 * np.pi, size=4)
        self._push_plant()

    def reset(self) -> None:
        self.t = 0.0
        self.diverged = False
        self.events = 0
        self.recover_t = None
        self._recover_run = 0
        self._disturbance_time = 0.0
        self.events_log = []
        self._last_logged = None
        self.sat_steps = 0
        self.steps = 0
        for key in self.history:
            self.history[key].clear()
        self._build()

    def clear_disturbance(self) -> None:
        self.wind_x = 0.0
        self.wind_z = 0.0
        self.torque = 0.0
        self.payload = float(M)
        self.motor = 1.0
        self.bias = 0.0
        self.noise_scale = 1.0
        self.sensor_delay = 0
        self.act_delay = 0
        self._disturbance_time = self.t
        self.recover_t = None
        self._recover_run = 0
        self._push_plant()

    def _push_plant(self) -> None:
        self.plant.m = float(self.payload)
        self.plant.inertia = float(I)
        self.plant.alpha[:] = float(self.motor)
        self.plant.wrench[:] = 0.0
        self.plant.wrench[0] = float(self.wind_x)
        self.plant.wrench[1] = float(self.wind_z)
        self.plant.wrench[2] = float(self.torque)
        self.plant.bias[:] = 0.0
        self.plant.bias[0] = float(self.bias)
        self.plant.bias[1] = float(self.bias)
        self.plant.sensor_delay = int(self.sensor_delay)
        self.plant.act_delay = int(self.act_delay)
        self.plant.noise_std = NOISE_STD * float(self.noise_scale)

    def step(self) -> None:
        if self.diverged:
            return
        if self.schedule is not None:
            self.schedule(self)
        self._push_plant()
        ref = hover_at(*self.target) if self.reference_mode == "point" else figure_eight(self.t)
        if hasattr(self.plant, "set_marker"):
            self.plant.set_marker(ref.x, ref.z)
        if self.mode == "b6":
            if self.oracle is None:
                raise RuntimeError("The oracle reference is supplied by the evaluation harness.")
            theta, comp = self.oracle(self.plant)
            probe = np.zeros(2)
        else:
            theta = self.agent.theta
            comp = self.agent.comp
            probe = self.agent.probe(self.t, float(self.y[2]), float(self.y[1] - ref.z))
        u, info = self.control.command(self.y, ref, theta, comp, probe)
        self.last_comp = np.asarray(comp, dtype=float).copy()
        self.y = self.plant.step(u)
        self.steps += 1
        if np.any(u <= 0.0) or np.any(u >= 1.0):
            self.sat_steps += 1
        self.est.step(self.y, u, theta if self.mode != "delta" else self.agent.theta)
        if self.mode == "delta":
            self.agent.observe_sample(self.est.delta, self.est.rho, u, float(self.y[2]))
            self.agent.maybe_update()
            self.agent.compensation(self.est.delta)
            action = self.agent.action
            if self.agent.last_write != "none" and self.agent._since == 0:
                self.events += 1
        else:
            self.agent.update(self.est.delta, u, float(self.y[2]), self.est.rho)
            action = self.agent.snapshot()["action"]
        truth = self.plant.hidden()["x"]
        pos = float(np.hypot(truth[0] - ref.x, truth[1] - ref.z))
        pitch = abs(float(truth[2] - ref.phi))
        self.history["t"].append(self.t)
        self.history["x"].append(float(truth[0]))
        self.history["z"].append(float(truth[1]))
        self.history["phi"].append(float(truth[2]))
        self.history["rx"].append(ref.x)
        self.history["rz"].append(ref.z)
        self.history["pos_err"].append(pos)
        self.history["pitch_err"].append(pitch)
        self.history["pred_err"].append(float(np.linalg.norm(self.est.delta)))
        self.history["effort"].append(float(u @ u))
        self.history["u1"].append(float(u[0]))
        self.history["u2"].append(float(u[1]))
        self.history["thrust"].append(float(info["thrust"]))
        self.history["action"].append(action)
        xhat = np.asarray(self.est.xhat, dtype=float)
        self.history["pred_x"].append(float(xhat[0]))
        self.history["pred_z"].append(float(xhat[1]))
        self.history["pred_phi"].append(float(xhat[2]))
        self.history["obs_x"].append(float(self.y[0]))
        self.history["obs_z"].append(float(self.y[1]))
        self.history["obs_phi"].append(float(self.y[2]))
        self.history["res_x"].append(float(self.est.delta[0]))
        self.history["res_z"].append(float(self.est.delta[1]))
        self.history["res_phi"].append(float(self.est.delta[2]))
        applied = np.asarray(comp, dtype=float)
        self.history["comp_x"].append(float(applied[0]))
        self.history["comp_z"].append(float(applied[1]))
        self.history["comp_phi"].append(float(applied[2]))
        label = self.decision_label()
        self.history["decision"].append(label)
        if label != self._last_logged:
            self.events_log.append((round(self.t, 2), label))
            self._last_logged = label
            if len(self.events_log) > 200:
                del self.events_log[:50]
        if pos < 0.05 and pitch < np.deg2rad(3.0):
            self._recover_run += 1
            if self.recover_t is None and self._recover_run * H >= 2.0:
                self.recover_t = self.t - self._disturbance_time
        else:
            self._recover_run = 0
        if pos > 2.0 or abs(float(truth[2])) > np.deg2rad(45.0):
            self.diverged = True
        self.t += H

    def decision_label(self) -> str:
        if self.mode == "delta":
            return f"{self.agent.decision} / {self.agent.equivalence} / {self.agent.action}"
        snap = self.agent.snapshot()
        return f"{snap.get('decision', self.mode)} / {snap.get('action', '')}"

    def pose(self) -> dict:
        truth = self.plant.hidden()["x"]
        return {"x": float(truth[0]), "z": float(truth[1]), "phi": float(truth[2]), "t": self.t}

    def monitor(self) -> dict:
        if self.mode == "delta":
            return self.agent.monitor(self.est)
        snap = self.agent.snapshot()
        return {
            "rho": self.est.rho.copy(),
            "delta": self.est.delta.copy(),
            "r": self.est.r.copy(),
            "scores": {},
            "sigmas": {},
            "equivalence": snap.get("decision", self.mode),
            "decision": snap.get("decision", self.mode),
            "ambiguous": False,
            "action": snap.get("action", ""),
            "theta": snap.get("theta", Theta().as_dict()),
            "compensator": np.asarray(snap.get("compensator", self.agent.comp), dtype=float).copy(),
            "dob": np.asarray(self.agent.comp, dtype=float).copy(),
            "wrench_hat": np.zeros(3),
            "excitation": 0.0,
            "sigma_min": float(self.calib.get("sigma_min", 0.0)),
            "probe_withheld": False,
            "last_write": "none",
        }
