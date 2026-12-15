"""Correctness checks. They do not read test seeds 100–129."""

from pathlib import Path

import numpy as np

from delta.config import G, H, M
from delta.controller import Gains
from delta.plant import Plant
from delta.reference import initial_state
from experiments.rank_checks import multiplicative_versus_additive, scalar_kernel, thrust_mass_slope
from experiments.rollout import rollout

ROOT = Path(__file__).resolve().parents[1]
CALIB = {
    "lambda": 1.0,
    "gamma": 0.5,
    "sigma_min": 0.0,
    "scales": np.ones(6),
    "h0_loss": 1.0,
    "tau_dob": 0.4,
    "b3_forget": 0.995,
    "b4_lr": 0.05,
    "b4_decay": 0.001,
    "b4_mlp_lr": 0.05,
}


def test_scalar_kernel_and_slope_identifiability():
    kernel = scalar_kernel()
    slope = thrust_mass_slope()
    split = multiplicative_versus_additive()
    assert kernel["passed"]
    assert slope["passed"]
    assert split["passed"]
    assert split["rank_one_thrust"] == 1


def test_nominal_flight_tracks():
    result = rollout("b0", 0, lambda _t, _p: None, CALIB, Gains(), duration=4.0, switch=None)
    assert not result.diverged
    assert result.rmse_a < 0.05


def test_wrench_changes_motion_and_residual_and_removal_changes_it_back():
    from delta.controller import CascadeController
    from delta.estimator import ResidualEstimator
    from delta.reference import figure_eight
    from delta.theta import Theta

    def fly(code: str, seconds: float = 1.5):
        plant = Plant(1)
        plant.set_state(initial_state(0.0))
        plant.apply_condition(code)
        y = plant.observe()
        control = CascadeController(Gains())
        control.reset(y)
        est = ResidualEstimator()
        est.reset(y)
        theta = Theta()
        last = None
        deltas = []
        for k in range(int(seconds / H)):
            ref = figure_eight(k * H)
            u, _ = control.command(y, ref, theta, np.zeros(3), np.zeros(2))
            y = plant.step(u)
            est.step(y, u, theta)
            last = plant.hidden()["x"].copy()
            if k > 30:
                deltas.append(est.delta[1])
        return last, float(np.mean(np.abs(deltas)))

    calm, calm_res = fly("C0")
    pushed, pushed_res = fly("S1A")
    assert abs(pushed[1] - calm[1]) > 0.01 or abs(pushed[4] - calm[4]) > 0.02
    assert pushed_res > calm_res
    # Removing the wrench is a different physical trajectory from leaving it on.
    held, _ = fly("S1A", seconds=2.0)
    plant = Plant(1)
    plant.set_state(initial_state(0.0))
    y = plant.observe()
    control = CascadeController(Gains())
    control.reset(y)
    theta = Theta()
    for k in range(int(2.0 / H)):
        plant.apply_condition("S1A" if k * H < 1.0 else "S1B")
        ref = figure_eight(k * H)
        u, _ = control.command(y, ref, theta, np.zeros(3), np.zeros(2))
        y = plant.step(u)
    removed = plant.hidden()["x"]
    assert np.linalg.norm(removed - held) > 1e-3


def test_residual_is_not_identically_zero():
    from delta.controller import CascadeController
    from delta.estimator import ResidualEstimator
    from delta.reference import figure_eight
    from delta.theta import Theta

    plant = Plant(2)
    plant.set_state(initial_state(0.0))
    plant.wrench[1] = 0.25 * M * G
    y = plant.observe()
    control = CascadeController(Gains())
    control.reset(y)
    est = ResidualEstimator()
    est.reset(y)
    theta = Theta()
    energy = 0.0
    for k in range(200):
        ref = figure_eight(k * H)
        u, _ = control.command(y, ref, theta, np.zeros(3), np.zeros(2))
        y = plant.step(u)
        est.step(y, u, theta)
        energy += float(est.delta @ est.delta)
    assert energy > 1e-4


def test_library_returns_every_hypothesis():
    from delta.library import fit_library

    rng = np.random.default_rng(0)
    n = 200
    hist = {
        "delta": rng.normal(size=(n, 3)),
        "rho": rng.normal(scale=0.01, size=(n, 6)),
        "u": 0.5 + 0.05 * rng.normal(size=(n, 2)),
        "phi": 0.05 * rng.normal(size=n),
    }
    fits = fit_library(hist, lam=0.1, scales=np.ones(6))
    names = {fit.name for fit in fits}
    assert names == {f"H{i}" for i in range(10)}


def test_b1_matches_b2_and_b5_on_the_same_residual():
    from delta.baselines import ArchitecturalWrench, DisturbanceObserver

    b1 = DisturbanceObserver(0.4, name="B1")
    b2 = DisturbanceObserver(0.4, name="B2")
    b5 = ArchitecturalWrench(0.4)
    rng = np.random.default_rng(0)
    for _ in range(50):
        delta = rng.normal(size=3)
        u = np.array([0.5, 0.5])
        b1.update(delta, u, 0.0, np.zeros(6))
        b2.update(delta, u, 0.0, np.zeros(6))
        b5.update(delta, u, 0.0, np.zeros(6))
    assert np.allclose(b1.comp, b2.comp)
    assert np.allclose(b1.comp, b5.comp)


def test_monitor_matches_the_policy_object():
    from delta.live import Flight

    flight = Flight("delta", 0, CALIB, Gains())
    for _ in range(30):
        flight.step()
    mon = flight.monitor()
    assert mon["decision"] == flight.agent.decision
    assert mon["action"] == flight.agent.action
    assert np.allclose(mon["compensator"], flight.agent.comp)
    assert np.allclose(mon["delta"], flight.est.delta)
    assert mon["ambiguous"] == flight.agent.ambiguous


def test_live_wind_changes_the_plant_and_clearing_it_changes_the_plant_again():
    from delta.live import Flight

    calm = Flight("b0", 3, CALIB, Gains())
    windy = Flight("b0", 3, CALIB, Gains())
    windy.wind_x = 0.08
    for _ in range(150):
        calm.step()
        windy.step()
    assert abs(windy.pose()["x"] - calm.pose()["x"]) > 0.01
    windy.wind_x = 0.0
    held = windy.pose()["x"]
    for _ in range(150):
        windy.step()
    assert abs(windy.pose()["x"] - held) > 1e-4


def test_reference_pitch_is_the_attitude_the_acceleration_requires():
    from delta.reference import figure_eight

    phis = [abs(figure_eight(t).phi) for t in np.linspace(0.0, 3.0, 90)]
    assert max(phis) > np.deg2rad(3.5)
    sample = figure_eight(0.4)
    assert abs(sample.phi - np.arctan2(-sample.ax, sample.az + G)) < 1e-9


def test_linear_residual_does_not_turn_heave_into_yaw():
    from delta.baselines import LinearResidual

    agent = LinearResidual(0.2, 0.0, scales=[0.4, 0.4, 4.5])
    command = np.array([0.5, 0.5])
    for _ in range(40):
        agent.update(np.array([0.0, 2.4, 0.0]), command, 0.0, np.zeros(6))
    assert abs(agent.comp[2]) < 0.2
    assert agent.comp[1] > 1.0


def test_mujoco_hover_holds_altitude_and_wind_moves_the_vehicle():
    from delta.mujoco_plant import MujocoPlant

    plant = MujocoPlant(0)
    plant.set_state(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    for _ in range(120):
        plant.step(np.array([0.5, 0.5]))
    assert abs(plant.hidden()["x"][1] - 1.0) < 0.05
    plant.wrench[0] = 0.08
    origin = plant.hidden()["x"][0]
    for _ in range(50):
        plant.step(np.array([0.5, 0.5]))
    assert plant.hidden()["x"][0] - origin > 0.05
    frame = plant.render(160, 90)
    assert frame.shape == (90, 160, 3)
    assert frame.std() > 5


def test_controllers_do_not_read_the_plant_record():
    banned = []
    allowed_view = {"plant.py", "live.py"}
    for path in (ROOT / "src" / "delta").glob("*.py"):
        if path.name in allowed_view:
            continue
        text = path.read_text(encoding="utf-8")
        if ".hidden(" in text:
            banned.append(path.name)
    assert banned == []
    view = (ROOT / "src" / "delta" / "live.py").read_text(encoding="utf-8")
    assert "observe_sample(self.plant" not in view
    assert ".update(self.plant" not in view
