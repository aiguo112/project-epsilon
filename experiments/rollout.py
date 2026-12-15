"""Closed-loop rollout. Ground truth is read only here, for scores and the oracle."""

from dataclasses import dataclass

import numpy as np

from delta.baselines import (
    ArchitecturalWrench,
    DisturbanceObserver,
    FixedNominal,
    LinearResidual,
    NeuralResidual,
    RecursiveLeastSquares,
)
from delta.config import (
    DIVERGE_PITCH,
    DIVERGE_POS,
    H,
    I,
    M,
    RECOVER_HOLD,
    RECOVER_PITCH,
    RECOVER_POS,
    SWITCH_TIME,
)
from delta.controller import CascadeController, Gains
from delta.estimator import ResidualEstimator
from delta.plant import Plant
from delta.policy import DeltaPolicy
from delta.reference import figure_eight, initial_state


@dataclass
class TrialResult:
    mode: str
    seed: int
    rmse_a: float
    rmse_b: float
    pitch_a: float
    pitch_b: float
    recovery_time: float
    recovered: bool
    diverged: bool
    false_write_rate: float
    n_windows: int
    n_false_writes: int
    probe_energy: float
    control_effort: float
    sat_fraction: float
    trace: dict | None = None


def _agent(mode: str, calib: dict):
    if mode == "delta":
        return DeltaPolicy(calib, probe=True)
    if mode == "b0":
        return FixedNominal()
    if mode in ("b1", "b2"):
        return DisturbanceObserver(calib["tau_dob"], name=mode.upper())
    if mode == "b3":
        return RecursiveLeastSquares(calib["b3_forget"])
    scales = calib.get("scales", (1.0, 1.0, 1.0))
    if mode == "b4_linear":
        return LinearResidual(calib["b4_lr"], calib["b4_decay"], scales=scales)
    if mode == "b4_mlp":
        return NeuralResidual(calib["b4_mlp_lr"], scales=scales)
    if mode == "b5":
        # Same calibrated wrench filter as B1. A second time constant would be an unregistered handicap.
        return ArchitecturalWrench(calib["tau_dob"])
    if mode == "b6":
        return FixedNominal()
    raise KeyError(mode)


def _oracle(plant: Plant):
    from experiments.oracle import matched_write

    return matched_write(plant.hidden())


def rollout(mode: str, seed: int, schedule, calib: dict, gains: Gains, duration: float = 20.0, trace: bool = False, switch: float | None = SWITCH_TIME, noise_std=None) -> TrialResult:
    plant = Plant(int(seed), noise_std=noise_std)
    plant.set_state(initial_state(0.0))
    y = plant.observe()
    control = CascadeController(gains)
    control.reset(y)
    est = ResidualEstimator()
    est.reset(y)
    agent = _agent(mode, calib)
    if hasattr(agent, "reset"):
        agent.reset()
    if mode == "delta":
        phases = np.random.default_rng(50_000 + int(seed)).uniform(0.0, 2.0 * np.pi, size=4)
        agent.phases = phases
    n = int(round(duration / H))
    pos_err = np.empty(n)
    pitch_err = np.empty(n)
    times = np.empty(n)
    effort = np.empty(n)
    sat = np.empty(n)
    probe_e = 0.0
    diverged = False
    diverge_at = n
    false_writes = 0
    windows = 0
    xs = [] if trace else None
    refs = [] if trace else None
    decisions = [] if trace else None
    deltas = [] if trace else None
    for k in range(n):
        t = k * H
        schedule(t, plant)
        ref = figure_eight(t)
        if mode == "b6":
            theta, comp = _oracle(plant)
            probe = np.zeros(2)
        else:
            theta = agent.theta
            comp = agent.comp if mode != "delta" else agent.comp
            probe = agent.probe(t, float(y[2]), float(y[1] - ref.z))
        u, _info = control.command(y, ref, theta, comp, probe)
        probe_e += float(probe @ probe) * H
        y = plant.step(u)
        est.step(y, u, theta if mode != "delta" else agent.theta)
        phi = float(y[2])
        if mode == "delta":
            agent.observe_sample(est.delta, est.rho, u, phi)
            before = agent.steps
            agent.maybe_update()
            if agent._since == 0:
                windows += 1
                if agent.last_write != "none":
                    false_writes += 1
            agent.compensation(est.delta)
        else:
            agent.update(est.delta, u, phi, est.rho)
            if k > 0 and k % 100 == 0:
                windows += 1
                th = agent.theta
                moved = (
                    abs(th.m - M) / M > 0.02
                    or abs(th.inertia - I) / I > 0.02
                    or abs(th.alpha1 - 1.0) > 0.02
                    or abs(th.alpha2 - 1.0) > 0.02
                    or float(np.linalg.norm(th.bias)) > 1e-3
                    or th.sensor_delay != 0
                    or th.act_delay != 0
                )
                if moved:
                    false_writes += 1
        truth = plant.hidden()["x"]
        epos = float(np.hypot(truth[0] - ref.x, truth[1] - ref.z))
        epitch = abs(float(truth[2] - ref.phi))
        if epos > DIVERGE_POS or abs(float(truth[2])) > DIVERGE_PITCH:
            diverged = True
            diverge_at = k
            pos_err[k:] = DIVERGE_POS
            pitch_err[k:] = DIVERGE_PITCH
            times[k:] = t
            effort[k:] = float(u @ u)
            sat[k:] = float(np.any(u <= 0.0) or np.any(u >= 1.0))
            break
        pos_err[k] = epos
        pitch_err[k] = epitch
        times[k] = t
        effort[k] = float(u @ u)
        sat[k] = float(np.any(u <= 0.0) or np.any(u >= 1.0))
        if trace and k % 2 == 0:
            xs.append(truth.copy())
            refs.append((ref.x, ref.z))
            deltas.append(est.delta.copy())
            if mode == "delta":
                decisions.append(agent.decision)
            else:
                decisions.append(agent.snapshot()["decision"])
    if switch is None:
        stage_a = pos_err[: max(diverge_at, 1)]
        stage_b = pos_err[:0]
        pitch_a = pitch_err[: max(diverge_at, 1)]
        pitch_b = pitch_err[:0]
        t_b = times[:0]
        p_b = pos_err[:0]
        h_b = pitch_err[:0]
    else:
        cut = int(switch / H)
        # Samples after a crash stay at the cap, so an early crash cannot report a small RMSE.
        stage_a = pos_err[:cut]
        stage_b = pos_err[cut:]
        pitch_a = pitch_err[:cut]
        pitch_b = pitch_err[cut:]
        end = diverge_at
        t_b = times[cut:end]
        p_b = pos_err[cut:end]
        h_b = pitch_err[cut:end]
    recovery, recovered = _recovery(t_b, p_b, h_b, switch)
    packed = None
    if trace:
        packed = {
            "x": np.asarray(xs),
            "ref": np.asarray(refs),
            "delta": np.asarray(deltas),
            "decision": decisions,
        }
    return TrialResult(
        mode=mode,
        seed=int(seed),
        rmse_a=float(np.sqrt(np.mean(stage_a**2))) if len(stage_a) else DIVERGE_POS,
        rmse_b=float(np.sqrt(np.mean(stage_b**2))) if len(stage_b) else DIVERGE_POS,
        pitch_a=float(np.mean(pitch_a)) if len(pitch_a) else DIVERGE_PITCH,
        pitch_b=float(np.mean(pitch_b)) if len(pitch_b) else DIVERGE_PITCH,
        recovery_time=recovery,
        recovered=recovered,
        diverged=diverged,
        false_write_rate=float(false_writes / windows) if windows else 0.0,
        n_windows=windows,
        n_false_writes=false_writes,
        probe_energy=probe_e,
        control_effort=float(np.mean(effort[: max(diverge_at, 1)])),
        sat_fraction=float(np.mean(sat[: max(diverge_at, 1)])),
        trace=packed,
    )


def _recovery(times, pos, pitch, switch):
    if switch is None or len(times) == 0:
        return float("nan"), False
    need = int(RECOVER_HOLD / H)
    ok = (pos < RECOVER_POS) & (pitch < RECOVER_PITCH)
    run = 0
    for i, flag in enumerate(ok):
        run = run + 1 if flag else 0
        if run >= need:
            return float(times[i] - switch), True
    return float(times[-1] - switch) if len(times) else float("nan"), False


def s1_schedule(t: float, plant: Plant) -> None:
    if t < SWITCH_TIME:
        plant.apply_condition("S1A")
    else:
        plant.apply_condition("S1B")


def fixed_schedule(code: str, scale: float = 1.0):
    def apply(_t, plant: Plant):
        plant.apply_condition(code, scale)

    return apply
