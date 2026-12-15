"""MuJoCo planar quadrotor. The analytical predictor is not used here.

step() returns the observation. hidden() is only for the view and the oracle harness.
"""

from collections import deque
from pathlib import Path
import queue
import threading

import numpy as np

from delta.config import H, I, K, M, NOISE_STD, U_MAX, U_MIN

_XML = Path(__file__).resolve().parent / "assets" / "planar_quad.xml"


class _RenderHub:
    """Owns the OpenGL context. Streamlit's script thread cannot make a WGL context current."""

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="delta-mujoco-view", daemon=True)
        self._thread.start()

    def render(self, slot: int, qpos: np.ndarray, qvel: np.ndarray, mocap: np.ndarray, width: int, height: int) -> np.ndarray:
        event = threading.Event()
        job = {
            "slot": int(slot),
            "qpos": np.asarray(qpos, dtype=float).copy(),
            "qvel": np.asarray(qvel, dtype=float).copy(),
            "mocap": np.asarray(mocap, dtype=float).copy(),
            "width": int(width),
            "height": int(height),
            "event": event,
            "frame": None,
            "error": None,
        }
        self._jobs.put(job)
        if not event.wait(2.0) or job["frame"] is None:
            raise RuntimeError(job["error"] or "MuJoCo view did not return a frame")
        return job["frame"]

    def _loop(self) -> None:
        import mujoco

        slots: dict[int, dict] = {}
        while True:
            job = self._jobs.get()
            try:
                key = (job["slot"], job["width"], job["height"])
                slot = slots.get(job["slot"])
                if slot is None or slot["size"] != (job["width"], job["height"]):
                    if slot is not None:
                        slot["renderer"].close()
                    model = mujoco.MjModel.from_xml_path(str(_XML))
                    data = mujoco.MjData(model)
                    renderer = mujoco.Renderer(model, job["height"], job["width"])
                    slot = {"model": model, "data": data, "renderer": renderer, "size": (job["width"], job["height"]), "used": 0}
                    slots[job["slot"]] = slot
                    while len(slots) > 4:
                        stale = min(slots, key=lambda item: slots[item]["used"])
                        if stale == job["slot"]:
                            break
                        slots[stale]["renderer"].close()
                        del slots[stale]
                slot["used"] = slot.get("used", 0) + 1
                data = slot["data"]
                data.qpos[:] = job["qpos"]
                data.qvel[:] = job["qvel"]
                data.mocap_pos[0] = job["mocap"]
                mujoco.mj_forward(slot["model"], data)
                camera = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(camera)
                camera.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
                camera.lookat[:] = [float(job["qpos"][0]), 0.0, float(job["qpos"][1])]
                camera.distance = 2.6
                camera.azimuth = 90.0
                camera.elevation = -28.0
                slot["renderer"].update_scene(data, camera=camera)
                job["frame"] = slot["renderer"].render().copy()
            except Exception as exc:
                job["error"] = str(exc)
            finally:
                job["event"].set()


_HUB: _RenderHub | None = None
_HUB_LOCK = threading.Lock()
_SLOT = 0
_SLOT_LOCK = threading.Lock()


def _hub() -> _RenderHub:
    global _HUB
    with _HUB_LOCK:
        if _HUB is None:
            _HUB = _RenderHub()
        return _HUB


def _next_slot() -> int:
    global _SLOT
    with _SLOT_LOCK:
        _SLOT += 1
        return _SLOT


class MujocoPlant:
    def __init__(self, seed: int, noise_std: np.ndarray | None = None):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(_XML))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = H
        self.body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "quad"))
        self.site1 = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "r1"))
        self.site2 = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "r2"))
        self.rng = np.random.default_rng(int(seed))
        self.noise_std = np.asarray(NOISE_STD if noise_std is None else noise_std, dtype=float)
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
        self._slot = _next_slot()
        self.frame = None
        self._sync_inertial()

    def _sync_inertial(self) -> None:
        iy = float(self.inertia)
        mass = float(self.m)
        if abs(float(self.model.body_mass[self.body]) - mass) < 1e-9 and abs(float(self.model.body_inertia[self.body, 1]) - iy) < 1e-12:
            return
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        self.model.body_mass[self.body] = mass
        self.model.body_inertia[self.body] = np.array([max(1e-6, 0.05 * iy), iy, iy])
        self.mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.mujoco.mj_forward(self.model, self.data)

    def set_state(self, x0: np.ndarray) -> None:
        x0 = np.asarray(x0, dtype=float)
        self.data.qpos[:] = [x0[0], x0[1], x0[2]]
        self.data.qvel[:] = [x0[3], x0[4], x0[5]]
        self.mujoco.mj_forward(self.model, self.data)
        self._x_hist.clear()
        for _ in range(16):
            self._x_hist.append(self._state())

    def set_marker(self, x: float, z: float) -> None:
        self.data.mocap_pos[0] = [float(x), 0.0, float(z)]

    def _state(self) -> np.ndarray:
        q, v = self.data.qpos, self.data.qvel
        return np.array([q[0], q[1], q[2], v[0], v[1], v[2]], dtype=float)

    def hidden(self) -> dict:
        return {
            "x": self._state(),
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
            self._motors = target.copy()
        self._sync_inertial()
        self.mujoco.mj_forward(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        rotation = self.data.xmat[self.body].reshape(3, 3)
        body_z = rotation[:, 2]
        # Hinge axis is -y, so a positive analytical torque is a positive joint acceleration.
        for site, thrust in ((self.site1, float(thrust_i[0])), (self.site2, float(thrust_i[1]))):
            self.mujoco.mj_applyFT(
                self.model,
                self.data,
                thrust * body_z,
                np.zeros(3),
                self.data.site_xpos[site],
                self.body,
                self.data.qfrc_applied,
            )
        self.data.xfrc_applied[self.body, 0] = float(self.wrench[0])
        self.data.xfrc_applied[self.body, 2] = float(self.wrench[1])
        self.data.xfrc_applied[self.body, 4] = -float(self.wrench[2])
        self.mujoco.mj_step(self.model, self.data)
        self._x_hist.append(self._state())
        return self.observe()

    def observe(self) -> np.ndarray:
        sensed = self._x_hist[-(1 + self.sensor_delay)]
        noise = self.rng.normal(0.0, self.noise_std)
        if self.colored:
            self._color = 0.95 * self._color + noise
            noise = self._color
        return sensed + self.bias + noise

    def render(self, width: int = 960, height: int = 540) -> np.ndarray:
        self.mujoco.mj_forward(self.model, self.data)
        mocap = np.array(self.data.mocap_pos[0], dtype=float) if self.model.nmocap else np.array([0.0, 0.0, 1.0])
        self.frame = _hub().render(self._slot, self.data.qpos, self.data.qvel, mocap, width, height)
        return self.frame
