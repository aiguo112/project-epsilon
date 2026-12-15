"""Selective adaptation. Reads residuals and commands. Never reads the plant evaluation record."""

from collections import deque

import numpy as np

from delta.config import (
    BETA_BIAS,
    BETA_DECAY,
    BETA_RATIO,
    BETA_WRENCH,
    H,
    I,
    M,
    PROBE_ALT_LIMIT,
    PROBE_COLLECTIVE,
    PROBE_DIFF,
    PROBE_FREQ,
    PROBE_PITCH_LIMIT,
    WINDOW,
)
from delta.library import HypothesisFit, fit_library
from delta.theta import Theta

PAIRS = (("H2", "H5"), ("H5", "H6"), ("H6", "H7"), ("H3", "H4"), ("H6", "H8"), ("H7", "H8"))


class DeltaPolicy:
    def __init__(self, calib: dict, probe: bool = True):
        self.lam = float(calib["lambda"])
        self.gamma = float(calib["gamma"])
        self.sigma_min = float(calib["sigma_min"])
        self.scales = np.asarray(calib["scales"], dtype=float)
        self.h0_loss = float(calib["h0_loss"])
        self.tau_dob = float(calib["tau_dob"])
        self.probe_enabled = probe
        self.phases = np.asarray(calib.get("probe_phases", [0.2, 1.1, 2.0, 0.7]), dtype=float)
        self.theta = Theta()
        self.comp = np.zeros(3)
        self.wrench_hat = np.zeros(3)
        self.dob = np.zeros(3)
        self.use_dob = False
        self.buf: deque[dict] = deque(maxlen=WINDOW)
        self.decision = "H0"
        self.equivalence = "H0"
        self.ambiguous = False
        self.action = "hold"
        self.scores: dict[str, float] = {}
        self.sigmas: dict[str, float] = {}
        self.last_write = "none"
        self.false_window = False
        self.probe_withheld = False
        self.excitation = 0.0
        self.steps = 0
        self._since = WINDOW

    def probe(self, t: float, phi: float, alt_err: float) -> np.ndarray:
        if not self.probe_enabled:
            self.probe_withheld = False
            return np.zeros(2)
        if abs(phi) > PROBE_PITCH_LIMIT or abs(alt_err) > PROBE_ALT_LIMIT:
            self.probe_withheld = True
            return np.zeros(2)
        self.probe_withheld = False
        f0, f1 = PROBE_FREQ
        collective = PROBE_COLLECTIVE * (
            np.sin(2 * np.pi * f0 * t + self.phases[0]) + 0.5 * np.sin(2 * np.pi * f1 * t + self.phases[1])
        )
        diff = PROBE_DIFF * (
            np.sin(2 * np.pi * f0 * t + self.phases[2]) + 0.5 * np.sin(2 * np.pi * f1 * t + self.phases[3])
        )
        return np.array([collective, diff], dtype=float)

    def observe_sample(self, delta, rho, u, phi) -> None:
        self.buf.append(
            {
                "delta": np.asarray(delta, dtype=float).copy(),
                "rho": np.asarray(rho, dtype=float).copy(),
                "u": np.asarray(u, dtype=float).copy(),
                "phi": float(phi),
            }
        )
        self._since += 1
        self.steps += 1

    def maybe_update(self) -> None:
        if len(self.buf) < WINDOW or self._since < WINDOW // 2:
            return
        self._since = 0
        hist = {
            "delta": np.stack([b["delta"] for b in self.buf]),
            "rho": np.stack([b["rho"] for b in self.buf]),
            "u": np.stack([b["u"] for b in self.buf]),
            "phi": np.array([b["phi"] for b in self.buf]),
        }
        fits = fit_library(hist, self.lam, self.scales)
        self._apply(fits)

    def _apply(self, fits: list[HypothesisFit]) -> None:
        by = {f.name: f for f in fits}
        ranked = sorted(fits, key=lambda f: (f.score, f.params))
        best, second = ranked[0], ranked[1]
        self.scores = {f.name: f.score for f in fits}
        self.sigmas = {f.name: f.sigma for f in fits}
        margin = second.score - best.score
        ambiguous = margin < self.gamma
        if best.name not in ("H0", "H1") and np.isfinite(best.sigma) and best.sigma < self.sigma_min:
            ambiguous = True
        group = [f.name for f in ranked if f.score - best.score <= self.gamma]
        for a, b in PAIRS:
            if a in by and b in by and abs(by[a].score - by[b].score) < self.gamma and best.name in (a, b):
                ambiguous = True
                group = sorted({a, b, *group})
        if not ambiguous and best.name == "H0" and by["H0"].loss > 0.25 * max(self.h0_loss, 1e-9):
            best = by["H1"]
        self.ambiguous = ambiguous
        if ambiguous:
            self.decision = "ambiguous"
            self.equivalence = "{" + ",".join(group) + "}"
            self.action = "fallback-compensator"
            self.use_dob = True
            self.last_write = "none"
            self.false_window = False
            self._decay()
        else:
            self.decision = best.name
            self.equivalence = best.name
            self.use_dob = False
            self._write(best)
        self.excitation = float(best.sigma if np.isfinite(best.sigma) else 0.0)

    def _decay(self) -> None:
        self.wrench_hat *= 1.0 - BETA_DECAY
        self.theta.m += BETA_DECAY * (M - self.theta.m)
        self.theta.inertia += BETA_DECAY * (I - self.theta.inertia)
        self.theta.alpha1 += BETA_DECAY * (1.0 - self.theta.alpha1)
        self.theta.alpha2 += BETA_DECAY * (1.0 - self.theta.alpha2)
        self.theta.bias *= 1.0 - BETA_DECAY
        self.theta.clip()

    def _write(self, fit: HypothesisFit) -> None:
        name = fit.name
        self.action = f"write-{name}"
        self.last_write = name if name in {"H2", "H3", "H4", "H6", "H7", "H8"} else "none"
        if name in {"H0", "H1"}:
            self.action = "hold"
            self.last_write = "none"
            self.use_dob = False
            self._decay()
            return
        if name == "H5":
            target = np.asarray(fit.estimate.get("accel", np.zeros(3)), dtype=float)
            self.wrench_hat = (1.0 - BETA_WRENCH) * self.wrench_hat + BETA_WRENCH * target
            self.last_write = "none"
        elif name == "H6":
            slope = float(fit.estimate.get("force_slope", 0.0))
            inv = 1.0 / self.theta.m + slope
            if inv > 1e-3:
                self.theta.m = (1.0 - BETA_RATIO) * self.theta.m + BETA_RATIO * (1.0 / inv)
        elif name == "H7":
            slope_f = float(fit.estimate.get("force_slope", 0.0))
            slope_t = float(fit.estimate.get("torque_slope", 0.0))
            inv_m = 1.0 / self.theta.m + slope_f
            inv_i = 1.0 / self.theta.inertia + slope_t
            if inv_m > 1e-3:
                self.theta.m = (1.0 - BETA_RATIO) * self.theta.m + BETA_RATIO * (1.0 / inv_m)
            if inv_i > 1.0:
                self.theta.inertia = (1.0 - BETA_RATIO) * self.theta.inertia + BETA_RATIO * (1.0 / inv_i)
        elif name == "H8":
            self.theta.alpha1 = (1.0 - BETA_RATIO) * self.theta.alpha1 + BETA_RATIO * float(np.clip(1.0 + fit.estimate.get("b1", 0.0), 0.3, 1.25))
            self.theta.alpha2 = (1.0 - BETA_RATIO) * self.theta.alpha2 + BETA_RATIO * float(np.clip(1.0 + fit.estimate.get("b2", 0.0), 0.3, 1.25))
        elif name == "H2":
            bias = np.asarray(fit.estimate.get("bias", np.zeros(3)), dtype=float)
            self.theta.bias[:3] = (1.0 - BETA_BIAS) * self.theta.bias[:3] + BETA_BIAS * bias
        elif name == "H3":
            self.theta.sensor_delay = int(fit.estimate.get("sensor_delay", 0))
        elif name == "H4":
            if fit.estimate.get("kind") == "delay":
                self.theta.act_delay = int(fit.estimate.get("delay", 0))
        elif name == "H9":
            self.use_dob = True
            self.action = "fallback-compensator"
            self.last_write = "none"
            self._decay()
        self.theta.clip()

    def compensation(self, delta: np.ndarray) -> np.ndarray:
        if self.use_dob:
            blend = min(H / max(self.tau_dob, 1e-3), 1.0)
            self.dob = (1.0 - blend) * self.dob + blend * np.asarray(delta, dtype=float)
            self.comp = self.dob.copy()
        else:
            self.dob *= 1.0 - min(H / max(self.tau_dob, 1e-3), 1.0)
            self.comp = self.wrench_hat.copy()
        return self.comp

    def monitor(self, estimator) -> dict:
        return {
            "rho": estimator.rho.copy(),
            "delta": estimator.delta.copy(),
            "r": estimator.r.copy(),
            "scores": dict(self.scores),
            "sigmas": dict(self.sigmas),
            "equivalence": self.equivalence,
            "decision": self.decision,
            "ambiguous": self.ambiguous,
            "action": self.action,
            "theta": self.theta.as_dict(),
            "compensator": self.comp.copy(),
            "dob": self.dob.copy(),
            "wrench_hat": self.wrench_hat.copy(),
            "excitation": self.excitation,
            "sigma_min": self.sigma_min,
            "probe_withheld": self.probe_withheld,
            "last_write": self.last_write,
        }
