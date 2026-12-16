"""MuJoCo planar quadrotor. The analytical predictor is not used here.

step() returns the observation. hidden() is only for the view and the oracle harness.

Motor thrust acts along the body axis. A force written into qfrc_applied before
mj_step keeps the direction from the start of the step, while the analytical RK4
model turns the thrust with the pitch inside the step. The thrust and the external
wrench are therefore applied from the passive-force callback, which MuJoCo evaluates
at every Runge-Kutta stage. With that change the two plants agree to round-off.
"""

from collections import deque
from pathlib import Path
import queue
import threading

import numpy as np

from delta.config import H, I, K, M, NOISE_STD, U_MAX, U_MIN

_XML = Path(__file__).resolve().parent / "assets" / "planar_quad.xml"

# Loading a model while the passive callback is installed raises inside MuJoCo,
# because the callback runs on an incomplete model. Loads and steps share one lock,
# and the callback is removed while a model is being loaded.
_ENGINE_LOCK = threading.RLock()
_PLANTS: dict[int, "MujocoPlant"] = {}


def _passive(model, data) -> None:
    plant = _PLANTS.get(id(model))
    if plant is not None:
        plant._apply_stage_forces(model, data)


def _load_model():
    import mujoco

    with _ENGINE_LOCK:
        mujoco.set_mjcb_passive(None)
        try:
            model = mujoco.MjModel.from_xml_path(str(_XML))
        finally:
            mujoco.set_mjcb_passive(_passive)
        return model


class _View:
    """Render-only copy of the model. It never steps, so it applies no forces."""

    def __init__(self, width: int, height: int) -> None:
        import mujoco

        self.model = _load_model()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.trail_rgba = np.array([0.40, 0.78, 0.98, 0.60], dtype=np.float32)
        self.ref_rgba = np.array([0.98, 0.78, 0.20, 0.40], dtype=np.float32)


class _RenderHub:
    """Owns the OpenGL context. Streamlit's script thread cannot make a WGL context current."""

    def __init__(self) -> None:
        self._jobs: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="delta-mujoco-view", daemon=True)
        self._thread.start()

    def render(self, job: dict) -> np.ndarray:
        event = threading.Event()
        job = dict(job, event=event, frame=None, error=None)
        self._jobs.put(job)
        if not event.wait(15.0) or job["frame"] is None:
            raise RuntimeError(job["error"] or "MuJoCo view did not return a frame")
        return job["frame"]

    def _loop(self) -> None:
        views: dict[tuple[int, int, int], _View] = {}
        while True:
            job = self._jobs.get()
            try:
                job["frame"] = self._draw(views, job)
            except Exception as exc:  # reported to the caller
                job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                job["event"].set()

    def _draw(self, views, job) -> np.ndarray:
        import mujoco

        key = (job["slot"], job["width"], job["height"])
        view = views.get(key)
        if view is None:
            if len(views) >= 6:
                old = next(iter(views))
                views.pop(old).renderer.close()
            view = _View(job["width"], job["height"])
            views[key] = view
        model, data = view.model, view.data
        qpos = job["qpos"]
        data.qpos[:] = qpos
        data.qvel[:] = job["qvel"]
        data.mocap_pos[:] = job["mocap_pos"]
        data.mocap_quat[:] = job["mocap_quat"]
        mujoco.mj_forward(model, data)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        look = job["lookat"]
        camera.lookat[:] = [float(look[0]), 0.0, float(look[1])]
        camera.distance = float(job["distance"])
        camera.azimuth = float(job["azimuth"])
        camera.elevation = float(job["elevation"])
        view.renderer.update_scene(data, camera=camera)
        scene = view.renderer.scene
        self._trail(scene, job.get("ref_trail"), view.ref_rgba, 0.0025)
        self._trail(scene, job.get("trail"), view.trail_rgba, 0.004)
        return view.renderer.render().copy()

    @staticmethod
    def _trail(scene, points, rgba, radius) -> None:
        import mujoco

        if points is None or len(points) < 2:
            return
        pts = np.asarray(points, dtype=float)
        stride = max(1, len(pts) // 180)
        pts = pts[::stride]
        capsule = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        for a, b in zip(pts[:-1], pts[1:]):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, capsule, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba)
            mujoco.mjv_connector(geom, capsule, radius, np.array([a[0], 0.0, a[1]]), np.array([b[0], 0.0, b[1]]))
            scene.ngeom += 1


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


def _quat_z(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])


def _quat_y(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2.0), 0.0, np.sin(angle / 2.0), 0.0])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


class MujocoPlant:
    def __init__(self, seed: int, noise_std: np.ndarray | None = None):
        import mujoco

        self.mujoco = mujoco
        self.model = _load_model()
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = H
        name = lambda kind, text: int(mujoco.mj_name2id(self.model, kind, text))
        self.body = name(mujoco.mjtObj.mjOBJ_BODY, "quad")
        self.site1 = name(mujoco.mjtObj.mjOBJ_SITE, "r1")
        self.site2 = name(mujoco.mjtObj.mjOBJ_SITE, "r2")
        self.mocap_of = {}
        for label in ("target", "rotor_fl", "rotor_fr", "rotor_rl", "rotor_rr", "wind_arrow"):
            bid = name(mujoco.mjtObj.mjOBJ_BODY, label)
            self.mocap_of[label] = int(self.model.body_mocapid[bid])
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
        self._thrust_now = np.full(2, 0.5 * K)
        self._u_hist: deque[np.ndarray] = deque(maxlen=16)
        self._x_hist: deque[np.ndarray] = deque(maxlen=16)
        for _ in range(16):
            self._u_hist.append(np.full(2, 0.5))
            self._x_hist.append(np.zeros(6))
        self._slot = _next_slot()
        self.frame = None
        self.rotor_phase = np.zeros(2)
        self.marker = np.array([0.0, 1.0])
        self.trail: list[tuple[float, float]] = []
        self.ref_trail: list[tuple[float, float]] = []
        _PLANTS[id(self.model)] = self
        self._sync_inertial()

    def _apply_stage_forces(self, model, data) -> None:
        data.qfrc_passive[:] = 0.0
        body_z = data.xmat[self.body].reshape(3, 3)[:, 2]
        for site, thrust in ((self.site1, float(self._thrust_now[0])), (self.site2, float(self._thrust_now[1]))):
            self.mujoco.mj_applyFT(
                model,
                data,
                thrust * body_z,
                np.zeros(3),
                data.site_xpos[site],
                self.body,
                data.qfrc_passive,
            )
        # Joint axes are +x, +z and -y. The generalized pitch force carries the sign of the
        # analytical external torque, which was checked against the analytical plant.
        data.qfrc_passive[0] += float(self.wrench[0])
        data.qfrc_passive[1] += float(self.wrench[1])
        data.qfrc_passive[2] += float(self.wrench[2])

    def _sync_inertial(self) -> None:
        iy = float(self.inertia)
        mass = float(self.m)
        if abs(float(self.model.body_mass[self.body]) - mass) < 1e-9 and abs(float(self.model.body_inertia[self.body, 1]) - iy) < 1e-12:
            return
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        self.model.body_mass[self.body] = mass
        self.model.body_inertia[self.body] = np.array([max(1e-6, 0.05 * iy), iy, iy])
        with _ENGINE_LOCK:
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
        self.trail.clear()
        self.ref_trail.clear()

    def set_marker(self, x: float, z: float) -> None:
        self.marker = np.array([float(x), float(z)])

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
        else:
            self._motors = target.copy()
        self._thrust_now = np.array(self._motors, dtype=float)
        self._sync_inertial()
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        with _ENGINE_LOCK:
            self.mujoco.mj_step(self.model, self.data)
        self._x_hist.append(self._state())
        # Visual rotor phase only. Front rotors follow motor 1, rear rotors follow motor 2.
        self.rotor_phase += 2.0 * np.pi * (6.0 + 30.0 * np.sqrt(np.clip(command, 0.0, 1.0))) * H
        state = self._state()
        self.trail.append((float(state[0]), float(state[1])))
        self.ref_trail.append((float(self.marker[0]), float(self.marker[1])))
        if len(self.trail) > 1500:
            del self.trail[:500]
            del self.ref_trail[:500]
        return self.observe()

    def observe(self) -> np.ndarray:
        sensed = self._x_hist[-(1 + self.sensor_delay)]
        noise = self.rng.normal(0.0, self.noise_std)
        if self.colored:
            self._color = 0.95 * self._color + noise
            noise = self._color
        return sensed + self.bias + noise

    def _visual_mocap(self) -> tuple[np.ndarray, np.ndarray]:
        pos = np.array(self.data.mocap_pos, dtype=float)
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (self.model.nmocap, 1))
        x, z, phi = (float(v) for v in self.data.qpos[:3])
        c, s = np.cos(phi), np.sin(phi)
        pos[self.mocap_of["target"]] = [self.marker[0], 0.0, self.marker[1]]
        rotors = (
            ("rotor_fl", 0.17, -0.17, 0, 1.0),
            ("rotor_fr", 0.17, 0.17, 0, -1.0),
            ("rotor_rl", -0.17, -0.17, 1, -1.0),
            ("rotor_rr", -0.17, 0.17, 1, 1.0),
        )
        for label, lx, ly, motor, spin in rotors:
            lz = 0.040
            idx = self.mocap_of[label]
            pos[idx] = [x + c * lx + s * lz, ly, z - s * lx + c * lz]
            # The pitch joint turns the body about -y by phi.
            quat[idx] = _quat_mul(_quat_y(-phi), _quat_z(spin * self.rotor_phase[motor]))
        wx, wz = float(self.wrench[0]), float(self.wrench[1])
        mag = float(np.hypot(wx, wz))
        idx = self.mocap_of["wind_arrow"]
        if mag > 1e-6:
            length = 0.30
            ux, uz = wx / mag, wz / mag
            pos[idx] = [x - 0.25 * ux - length * ux, 0.0, z + 0.28 - length * uz]
            quat[idx] = _quat_y(-np.arctan2(wz, wx))
        else:
            pos[idx] = [0.0, 0.0, -5.0]
        return pos, quat

    def render(
        self,
        width: int = 960,
        height: int = 540,
        azimuth: float = 140.0,
        elevation: float = -16.0,
        distance: float = 0.95,
        trails: bool = True,
        follow: bool = True,
    ) -> np.ndarray:
        self.mujoco.mj_forward(self.model, self.data)
        pos, quat = self._visual_mocap()
        state = self._state()
        look = (state[0], state[1]) if follow else (0.0, 0.9)
        job = {
            "slot": self._slot,
            "qpos": np.array(self.data.qpos, dtype=float),
            "qvel": np.array(self.data.qvel, dtype=float),
            "mocap_pos": pos,
            "mocap_quat": quat,
            "width": int(width),
            "height": int(height),
            "azimuth": float(azimuth),
            "elevation": float(elevation),
            "distance": float(distance),
            "lookat": look,
            "trail": list(self.trail) if trails else None,
            "ref_trail": list(self.ref_trail) if trails else None,
        }
        self.frame = _hub().render(job)
        return self.frame
