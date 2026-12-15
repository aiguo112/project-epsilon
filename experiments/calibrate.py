"""Calibration on seeds 0–7 only. Test seeds are not read."""

import json

import numpy as np

from delta.config import CALIBRATION_SEEDS, G, H, M, RESULTS
from delta.controller import Gains
from delta.estimator import ResidualEstimator, channel_vector
from delta.library import fit_library
from delta.plant import Plant
from delta.reference import figure_eight, initial_state
from experiments.rollout import rollout

QUIET = {
    "lambda": 1.0,
    "gamma": 1.0,
    "sigma_min": 0.0,
    "scales": np.ones(6),
    "h0_loss": 1.0,
    "tau_dob": 0.5,
    "b3_forget": 0.99,
    "b4_lr": 0.05,
    "b4_decay": 0.001,
    "b4_mlp_lr": 0.05,
}


def _none(_t, _plant):
    return None


def tune_gains() -> Gains:
    best = None
    best_score = np.inf
    noise = np.zeros(6)
    for kp in (4.0, 8.0, 12.0):
        for kd in (3.0, 6.0, 9.0):
            for kp_phi in (36.0, 64.0, 100.0):
                for kd_phi in (8.0, 14.0, 20.0):
                    gains = Gains(kp, kd, kp, kd, kp_phi, kd_phi)
                    result = rollout("b0", 0, _none, QUIET, gains, duration=5.0, switch=None, noise_std=noise)
                    if result.diverged:
                        continue
                    if result.rmse_a < best_score:
                        best_score = result.rmse_a
                        best = gains
    if best is None:
        raise RuntimeError("Every nominal gain in the predeclared grid diverged.")
    return best, float(best_score)


def _fly_nominal(gains: Gains, seed: int, seconds: float = 6.0):
    plant = Plant(seed)
    plant.set_state(initial_state(0.0))
    y = plant.observe()
    from delta.controller import CascadeController

    control = CascadeController(gains)
    control.reset(y)
    est = ResidualEstimator()
    est.reset(y)
    from delta.theta import Theta

    theta = Theta()
    comp = np.zeros(3)
    rows = []
    n = int(seconds / H)
    for k in range(n):
        ref = figure_eight(k * H)
        u, _ = control.command(y, ref, theta, comp, np.zeros(2))
        y = plant.step(u)
        est.step(y, u, theta)
        if k > 20:
            rows.append(channel_vector(est.delta, est.rho))
    return np.asarray(rows)


def calibrate() -> dict:
    gains, nominal_rmse = tune_gains()
    chunks = [_fly_nominal(gains, seed) for seed in CALIBRATION_SEEDS[:4]]
    samples = np.concatenate(chunks, axis=0)
    scales = np.std(samples, axis=0)
    scales = np.maximum(scales, 1e-4)
    whitened = samples / scales
    lam = float(np.mean(whitened**2))
    # Window losses of the nominal hypothesis, for gamma.
    losses = []
    sigmas = []
    for seed in CALIBRATION_SEEDS[:4]:
        result_rows = _window_stats(gains, seed, scales, lam)
        losses.extend(result_rows["losses"])
        sigmas.extend(result_rows["sigmas"])
    h0_loss = float(np.mean(losses)) if losses else 1.0
    gamma = 0.05 * h0_loss
    sigma_min = float(np.quantile(sigmas, 0.10)) if sigmas else 0.0
    tau, tau_score = _tune_tau(gains, lam, gamma, sigma_min, scales, h0_loss)
    b4_lr, b4_decay = _tune_linear(gains, tau, lam, gamma, sigma_min, scales, h0_loss)
    b3_forget = _tune_b3(gains, tau, lam, gamma, sigma_min, scales, h0_loss, b4_lr, b4_decay)
    b4_mlp_lr = _tune_mlp(gains, tau, lam, gamma, sigma_min, scales, h0_loss, b4_lr, b4_decay, b3_forget)
    calib = {
        "gains": gains.as_dict(),
        "nominal_rmse": nominal_rmse,
        "lambda": lam,
        "gamma": gamma,
        "sigma_min": sigma_min,
        "scales": scales.tolist(),
        "h0_loss": h0_loss,
        "tau_dob": tau,
        "tau_score": tau_score,
        "b3_forget": b3_forget,
        "b4_lr": b4_lr,
        "b4_decay": b4_decay,
        "b4_mlp_lr": b4_mlp_lr,
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "b1_b2_b5_same_filter": True,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "calibration.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return calib


def _window_stats(gains, seed, scales, lam):
    from delta.controller import CascadeController
    from delta.theta import Theta

    plant = Plant(seed)
    plant.set_state(initial_state(0.0))
    y = plant.observe()
    control = CascadeController(gains)
    control.reset(y)
    est = ResidualEstimator()
    est.reset(y)
    theta = Theta()
    hist = []
    losses = []
    sigmas = []
    n = int(6.0 / H)
    for k in range(n):
        t = k * H
        ref = figure_eight(t)
        # Exciting probe, independent of the sensor stream. Used only to measure singular values.
        probe = 0.025 * np.array([np.sin(2 * np.pi * 0.5 * t), np.sin(2 * np.pi * 0.5 * t + 1.0)])
        u, _ = control.command(y, ref, theta, np.zeros(3), probe)
        y = plant.step(u)
        est.step(y, u, theta)
        hist.append((est.delta.copy(), est.rho.copy(), u.copy(), float(y[2])))
        if len(hist) >= 200 and k % 100 == 0:
            window = hist[-200:]
            packed = {
                "delta": np.stack([h[0] for h in window]),
                "rho": np.stack([h[1] for h in window]),
                "u": np.stack([h[2] for h in window]),
                "phi": np.array([h[3] for h in window]),
            }
            fits = fit_library(packed, lam, scales)
            by = {f.name: f for f in fits}
            losses.append(by["H0"].loss)
            sigmas.append(by["H6"].sigma)
    return {"losses": losses, "sigmas": sigmas}


def _bundle(gains, tau, lam, gamma, sigma_min, scales, h0_loss, **extra):
    data = {
        "lambda": lam,
        "gamma": gamma,
        "sigma_min": sigma_min,
        "scales": scales,
        "h0_loss": h0_loss,
        "tau_dob": tau,
        "b3_forget": 0.995,
        "b4_lr": 0.05,
        "b4_decay": 0.001,
        "b4_mlp_lr": 0.05,
    }
    data.update(extra)
    return data


def _score(mode, gains, calib, schedule, seconds=8.0):
    scores = []
    for seed in CALIBRATION_SEEDS[:2]:
        result = rollout(mode, seed, schedule, calib, gains, duration=seconds, switch=None)
        scores.append(result.rmse_a if not result.diverged else 10.0)
    return float(np.mean(scores))


def _sine(t, plant):
    plant.wrench[1] = 0.20 * M * G * np.sin(2.0 * np.pi * 0.3 * t)


def _tune_tau(gains, lam, gamma, sigma_min, scales, h0_loss):
    best_tau, best = 0.5, np.inf
    for tau in (0.2, 0.4, 0.8, 1.5):
        calib = _bundle(gains, tau, lam, gamma, sigma_min, scales, h0_loss)
        score = _score("b1", gains, calib, _sine)
        if score < best:
            best, best_tau = score, tau
    return best_tau, best


def _tune_linear(gains, tau, lam, gamma, sigma_min, scales, h0_loss):
    best, best_lr, best_decay = np.inf, 0.05, 0.001
    for lr in (0.02, 0.08, 0.2):
        for decay in (0.0005, 0.002):
            calib = _bundle(gains, tau, lam, gamma, sigma_min, scales, h0_loss, b4_lr=lr, b4_decay=decay)
            score = _score("b4_linear", gains, calib, _sine, seconds=6.0)
            if score < best:
                best, best_lr, best_decay = score, lr, decay
    return best_lr, best_decay


def _tune_b3(gains, tau, lam, gamma, sigma_min, scales, h0_loss, lr, decay):
    best, best_f = np.inf, 0.995
    for forget in (0.98, 0.995, 0.999):
        calib = _bundle(
            gains, tau, lam, gamma, sigma_min, scales, h0_loss, b4_lr=lr, b4_decay=decay, b3_forget=forget
        )
        score = _score("b3", gains, calib, _sine, seconds=6.0)
        if score < best:
            best, best_f = score, forget
    return best_f


def _tune_mlp(gains, tau, lam, gamma, sigma_min, scales, h0_loss, lr, decay, forget):
    best, best_lr = np.inf, 0.05
    for mlp_lr in (0.01, 0.05):
        calib = _bundle(
            gains,
            tau,
            lam,
            gamma,
            sigma_min,
            scales,
            h0_loss,
            b4_lr=lr,
            b4_decay=decay,
            b3_forget=forget,
            b4_mlp_lr=mlp_lr,
        )
        score = _score("b4_mlp", gains, calib, _sine, seconds=4.0)
        if score < best:
            best, best_lr = score, mlp_lr
    return best_lr
