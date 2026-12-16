"""Checks for the MuJoCo integration, the lab scenarios and the app. They do not read test seeds 100-129."""

import json
from pathlib import Path

import numpy as np

from delta.config import M, RESULTS
from delta.controller import Gains
from delta.live import Flight
from delta.plant import Plant
from delta.reference import initial_state
from delta.scenarios import SCENARIOS, apply_scenario

ROOT = Path(__file__).resolve().parents[1]
CALIB = json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))
GAINS = Gains(**CALIB["gains"])


def _flight(mode, backend, seed=3):
    f = Flight(mode, seed, CALIB, GAINS)
    f.backend = backend
    f.reset()
    return f


def test_mujoco_matches_the_analytical_plant_step_for_step():
    from delta.mujoco_plant import MujocoPlant

    conditions = {
        "nominal": lambda p: None,
        "wind_and_torque": lambda p: p.wrench.__setitem__(slice(None), [0.05, 0.0736, 0.0005]),
        "payload": lambda p: setattr(p, "m", 0.042),
        "motor_loss": lambda p: p.alpha.__setitem__(slice(None), 0.65),
        "actuator_lag": lambda p: setattr(p, "tau_m", 0.05),
    }
    for name, condition in conditions.items():
        a, b = Plant(5), MujocoPlant(5)
        a.set_state(initial_state(0.0))
        b.set_state(initial_state(0.0))
        for k in range(60):
            condition(a)
            condition(b)
            u = np.array([0.5 + 0.06 * np.sin(0.09 * k), 0.5 + 0.05 * np.cos(0.06 * k)])
            a.step(u)
            b.step(u)
            xa, xb = a.hidden()["x"], b.hidden()["x"]
            diff = np.abs(xa - xb)
            diff[2] = abs((xa[2] - xb[2] + np.pi) % (2 * np.pi) - np.pi)
            assert np.all(diff < 1e-9), (name, k, diff)


def test_mujoco_closed_loop_matches_analytical_for_the_default_controller():
    a = _flight("b1", "analytical")
    b = _flight("b1", "mujoco")
    for _ in range(800):
        a.step()
        b.step()
    assert np.allclose(a.history["x"], b.history["x"], atol=1e-9)
    assert np.allclose(a.history["phi"], b.history["phi"], atol=1e-9)


def test_mujoco_render_shows_the_drone_and_camera_changes_the_view():
    f = _flight("b1", "mujoco")
    for _ in range(100):
        f.step()
    a = f.plant.render(320, 200, azimuth=140, elevation=-16, distance=1.3)
    b = f.plant.render(320, 200, azimuth=90, elevation=-4, distance=1.45)
    assert a.shape == (200, 320, 3) and a.std() > 5
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 1.0


def test_every_scenario_runs_real_dynamics_on_both_backends():
    assert len(SCENARIOS) == 9
    for scenario in SCENARIOS:
        finals = []
        for backend in ("analytical", "mujoco"):
            f = _flight("b1", backend, seed=0)
            apply_scenario(scenario, f)
            for _ in range(300):
                f.step()
            finals.append(np.array([f.history["x"], f.history["z"], f.history["phi"]]))
        assert len(f.history["t"]) > 0
        assert np.allclose(finals[0], finals[1], atol=1e-8), scenario.key


def test_scenario_schedule_applies_and_removes_wind():
    from delta.scenarios import SCENARIO_BY_KEY

    f = _flight("b1", "mujoco", seed=0)
    apply_scenario(SCENARIO_BY_KEY["gust"], f)
    seen_on = False
    for _ in range(500):
        f.step()
        if 3.1 < f.t < 4.4 and f.wind_x > 0.05:
            seen_on = True
    assert seen_on
    assert f.wind_x == 0.0


def test_hover_scenario_starts_at_rest_and_holds():
    from delta.scenarios import SCENARIO_BY_KEY

    f = _flight("b1", "mujoco", seed=0)
    apply_scenario(SCENARIO_BY_KEY["hover"], f)
    assert f.reference_mode == "point"
    for _ in range(1000):
        f.step()
    assert not f.diverged
    assert f.history["pos_err"][-1] < 0.02


def test_payload_and_motor_changes_alter_the_mujoco_response():
    base = _flight("b0", "mujoco", seed=1)
    heavy = _flight("b0", "mujoco", seed=1)
    heavy.payload = 1.4 * M
    weak = _flight("b0", "mujoco", seed=1)
    weak.motor = 0.7
    for _ in range(300):
        base.step()
        heavy.step()
        weak.step()
    assert abs(heavy.pose()["z"] - base.pose()["z"]) > 0.01
    assert abs(weak.pose()["z"] - base.pose()["z"]) > 0.01
    assert abs(float(heavy.plant.model.body_mass[heavy.plant.body]) - 1.4 * M) < 1e-9


def test_sensor_latency_delays_the_observation():
    from delta.mujoco_plant import MujocoPlant

    p = MujocoPlant(2)
    p.noise_std = np.zeros(6)
    p.set_state(initial_state(0.0))
    p.sensor_delay = 3
    obs = []
    truth = []
    for _ in range(10):
        obs.append(p.step(np.array([0.55, 0.5])))
        truth.append(p.hidden()["x"].copy())
    assert np.allclose(obs[6], truth[3], atol=1e-12)


def test_monitor_history_records_prediction_residual_and_decisions():
    f = _flight("b1", "mujoco")
    for _ in range(50):
        f.step()
    for key in ("pred_x", "obs_x", "res_z", "comp_z", "decision"):
        assert len(f.history[key]) == 50
    assert "disturbance-observer" in f.history["decision"][-1]


def test_registered_results_are_unchanged():
    for name in ("s1_per_seed.csv", "s1_summary.json", "gates.json"):
        assert (RESULTS / name).read_bytes() == (RESULTS / "registered" / name).read_bytes()
    gates = json.loads((RESULTS / "registered" / "gates.json").read_text(encoding="utf-8"))
    assert gates["decision"] == "NO-GO"


def test_app_starts_with_the_disturbance_observer_and_controls_respond():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "lab.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert at.session_state["primary"].mode == "b1"
    assert at.session_state["primary"].backend == "mujoco"
    [b for b in at.button if b.label.endswith("Start")][0].click().run()
    assert at.session_state["running"]
    for _ in range(10):
        at.run()
    assert at.session_state["primary"].t > 0.1
    assert not at.exception
    [s for s in at.slider if s.label == "Sensor latency (steps of 10 ms)"][0].set_value(2).run()
    assert at.session_state["primary"].sensor_delay == 2
    assert at.session_state["compare"].sensor_delay == 2
    [b for b in at.button if b.label == "Remove all disturbances"][0].click().run()
    assert at.session_state["primary"].sensor_delay == 0
    [s for s in at.selectbox if s.label == "Demonstration scenario"][0].select("9 · Controller comparison challenge").run()
    assert at.session_state["compare"].mode == "delta"
    assert not at.exception
    [r for r in at.radio if r.label == "Section"][0].set_value("Registered benchmark").run()
    assert not at.exception
