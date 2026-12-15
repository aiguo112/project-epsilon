"""Hypothesis library H0–H9. Least squares on observable residuals only."""

from dataclasses import dataclass, field

import numpy as np

from delta.config import DELAY_SET, H, K, L_ARM, LAG_SET, M


@dataclass
class HypothesisFit:
    name: str
    loss: float
    params: int
    score: float
    sigma: float
    estimate: dict = field(default_factory=dict)


def _ls(reg: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coef, *_ = np.linalg.lstsq(reg, target, rcond=1e-8)
    return coef, reg @ coef


def _sigma(reg: np.ndarray) -> float:
    if reg.size == 0:
        return 0.0
    centered = reg - reg.mean(axis=0, keepdims=True)
    if centered.shape[1] == 0:
        return 0.0
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular.size == 0:
        return 0.0
    return float(singular.min())


def fit_library(hist: dict, lam: float, scales: np.ndarray) -> list[HypothesisFit]:
    """Score each hypothesis on a held-out suffix of one window.

    hist arrays are length N and already restricted to past samples.
    """
    delta = np.asarray(hist["delta"], dtype=float)
    rho = np.asarray(hist["rho"], dtype=float)
    u = np.asarray(hist["u"], dtype=float)
    phi = np.asarray(hist["phi"], dtype=float)
    n = len(delta)
    n_hold = max(20, int(0.25 * n))
    sl = slice(0, n - n_hold)
    ho = slice(n - n_hold, n)
    inv_s = 1.0 / np.maximum(scales, 1e-6)

    def pack(d_pred: np.ndarray, r_pred: np.ndarray) -> np.ndarray:
        raw = np.column_stack([d_pred, r_pred[:, :3]])
        return raw * inv_s

    target = pack(delta, rho)
    t_fit, t_ho = target[sl], target[ho]
    zero_d = np.zeros_like(delta)
    zero_r = np.zeros_like(rho)

    fits: list[HypothesisFit] = []

    pred0 = pack(zero_d, zero_r)
    loss0 = float(np.sum((t_ho - pred0[ho]) ** 2))
    fits.append(HypothesisFit("H0", loss0, 0, loss0, np.inf, {}))

    # H1 uses the same predictor as H0. It is selected later if nothing structured wins
    # and the held-out energy matches sensor noise. Parameter count marks the variance.
    fits.append(HypothesisFit("H1", loss0, 1, loss0 + lam, np.inf, {"variance": loss0 / max(t_ho.size, 1)}))

    # H2: constant measurement bias on position and pitch. Predicts no acceleration residual.
    bias = rho[sl, :3].mean(axis=0)
    r_hat = np.repeat(bias.reshape(1, 3), n, axis=0)
    # keep velocity innovations at 0 in the 6-channel vector; rho[:, 3:] unused
    r_full = np.zeros_like(rho)
    r_full[:, :3] = r_hat
    pred = pack(zero_d, r_full)
    loss = float(np.sum((t_ho - pred[ho]) ** 2))
    fits.append(HypothesisFit("H2", loss, 3, loss + 3 * lam, float(np.linalg.norm(np.ones(n - n_hold))), {"bias": bias}))

    # H5: constant acceleration residual (wrench / inertia).
    c = delta[sl].mean(axis=0)
    d_hat = np.repeat(c.reshape(1, 3), n, axis=0)
    pred = pack(d_hat, zero_r)
    loss = float(np.sum((t_ho - pred[ho]) ** 2))
    fits.append(HypothesisFit("H5", loss, 3, loss + 3 * lam, float(np.sqrt(n - n_hold)), {"accel": c}))

    thrust = K * (u[:, 0] + u[:, 1])
    torque = L_ARM * K * (u[:, 0] - u[:, 1])
    rx = -thrust * np.sin(phi)
    rz = thrust * np.cos(phi)

    # H6: one force-channel slope. Demeaned so a constant wrench is not absorbed.
    direction = np.column_stack([rx, rz])
    direction = direction - direction.mean(axis=0, keepdims=True)
    # scalar s: delta_xz ≈ s * [rx, rz]
    a_col = np.concatenate([direction[sl, 0], direction[sl, 1]])
    b_col = np.concatenate([delta[sl, 0], delta[sl, 1]])
    denom = float(a_col @ a_col) + 1e-12
    s = float(a_col @ b_col) / denom
    d_s = np.zeros_like(delta)
    d_s[:, 0] = s * direction[:, 0]
    d_s[:, 1] = s * direction[:, 1]
    pred = pack(d_s, zero_r)
    loss = float(np.sum((t_ho - pred[ho]) ** 2))
    sig = float(np.std(direction[sl]))
    fits = [f for f in fits if f.name != "H6"]
    fits.append(HypothesisFit("H6", loss, 1, loss + lam, sig, {"force_slope": s}))

    # H7: force slope plus torque slope.
    tcol = torque - torque.mean()
    a_f = np.concatenate([direction[sl, 0], direction[sl, 1], np.zeros(n - n_hold)])
    # build normal equations for [s_f, s_t]
    y6 = np.concatenate([delta[sl, 0], delta[sl, 1], delta[sl, 2]])
    col_f = np.concatenate([direction[sl, 0], direction[sl, 1], np.zeros(sl.stop - sl.start)])
    col_t = np.concatenate([np.zeros(sl.stop - sl.start), np.zeros(sl.stop - sl.start), tcol[sl]])
    reg7 = np.column_stack([col_f, col_t])
    coef7, _ = _ls(reg7, y6)
    d7 = np.zeros_like(delta)
    d7[:, 0] = coef7[0] * direction[:, 0]
    d7[:, 1] = coef7[0] * direction[:, 1]
    d7[:, 2] = coef7[1] * tcol
    pred = pack(d7, zero_r)
    loss = float(np.sum((t_ho - pred[ho]) ** 2))
    sig = _sigma(np.column_stack([direction[sl], tcol[sl]]))
    fits.append(HypothesisFit("H7", loss, 2, loss + 2 * lam, sig, {"force_slope": float(coef7[0]), "torque_slope": float(coef7[1])}))

    # H8: separate motor effectiveness, nominal mass and inertia.
    sphi = np.sin(phi)
    cphi = np.cos(phi)
    inv_m = 1.0 / M
    inv_i = 1.0 / (2.0e-5)
    # e ≈ B [b1, b2], with columns from each motor
    def motor_effect(which: int) -> np.ndarray:
        uu = u[:, which]
        out = np.zeros_like(delta)
        out[:, 0] = -inv_m * K * uu * sphi
        out[:, 1] = inv_m * K * uu * cphi
        sign = 1.0 if which == 0 else -1.0
        out[:, 2] = sign * (L_ARM * K * inv_i) * uu
        return out

    e1 = motor_effect(0)
    e2 = motor_effect(1)
    # demean so a pure constant wrench is not fit by a bias in alpha
    e1c = e1 - e1.mean(axis=0, keepdims=True)
    e2c = e2 - e2.mean(axis=0, keepdims=True)
    rows = np.concatenate([e1c[sl], e2c[sl]], axis=1) if False else np.column_stack(
        [e1c[sl].reshape(-1), e2c[sl].reshape(-1)]
    )
    targ = delta[sl].reshape(-1)
    coef8, _ = _ls(rows, targ)
    d8 = coef8[0] * e1c + coef8[1] * e2c
    pred = pack(d8, zero_r)
    loss = float(np.sum((t_ho - pred[ho]) ** 2))
    sig = _sigma(np.column_stack([e1c[sl].reshape(-1), e2c[sl].reshape(-1)])[: max(n // 5, 8)])
    # sigma of the motor-command difference is the excitation that separates asymmetry
    sig = float(np.std((u[sl, 0] - u[sl, 1])))
    fits.append(
        HypothesisFit(
            "H8",
            loss,
            2,
            loss + 2 * lam,
            sig,
            {"b1": float(coef8[0]), "b2": float(coef8[1])},
        )
    )

    # H3 / H4: finite candidate delays and lags. One degree of freedom (the index).
    best_delay = None
    best_delay_loss = np.inf
    best_delay_pred = zero_d
    for lag in DELAY_SET:
        if lag >= n_hold:
            continue
        shifted = np.vstack([np.repeat(delta[:1], lag, axis=0), delta[:-lag]])
        # Predicting the current residual by the nominal-accel mismatch of a delayed command:
        # compare observed accel to the nominal accel implied by u[k-lag], expressed as
        # delta_delay = a_meas - a_nom(u_delayed) = delta + a_nom(u) - a_nom(u_delayed).
        # We do not have a_nom history separately; use a regression on (u[k] - u[k-lag]).
        du = u - np.vstack([np.repeat(u[:1], lag, axis=0), u[:-lag]])
        reg_d = np.column_stack([du[:, 0], du[:, 1]])
        reg_d = reg_d - reg_d.mean(axis=0, keepdims=True)
        coef_d, _ = _ls(reg_d[sl], delta[sl, :2])
        dlt = np.zeros_like(delta)
        dlt[:, :2] = reg_d @ coef_d
        pred = pack(dlt, zero_r)
        loss = float(np.sum((t_ho - pred[ho]) ** 2))
        if loss < best_delay_loss:
            best_delay_loss = loss
            best_delay = lag
            best_delay_pred = dlt
    if best_delay is None:
        best_delay = 0
        best_delay_loss = loss0
    sig_d = float(np.std(np.diff(u[sl], axis=0))) if n > n_hold + 2 else 0.0
    fits.append(HypothesisFit("H4", best_delay_loss, 1, best_delay_loss + lam, sig_d, {"delay": int(best_delay), "kind": "delay"}))

    best_lag = None
    best_lag_loss = np.inf
    for tau in LAG_SET:
        # Discrete lag state relative to the command, one coefficient.
        blend = min(H / tau, 1.0)
        lagged = np.zeros_like(u)
        state = u[0].copy()
        for i in range(n):
            state = (1.0 - blend) * state + blend * u[i]
            lagged[i] = state
        du = u - lagged
        reg_d = np.column_stack([du[:, 0], du[:, 1]])
        reg_d = reg_d - reg_d.mean(axis=0, keepdims=True)
        coef_d, _ = _ls(reg_d[sl], delta[sl, :2])
        dlt = np.zeros_like(delta)
        dlt[:, :2] = reg_d @ coef_d
        pred = pack(dlt, zero_r)
        loss = float(np.sum((t_ho - pred[ho]) ** 2))
        if loss < best_lag_loss:
            best_lag_loss = loss
            best_lag = tau
    # Keep the better of pure delay and lag under the single H4 label, and record the rival.
    if best_lag_loss + lam < fits[-1].score:
        fits[-1] = HypothesisFit("H4", best_lag_loss, 1, best_lag_loss + lam, sig_d, {"lag": float(best_lag), "kind": "lag"})
    fits.append(HypothesisFit("H3", best_delay_loss, 1, best_delay_loss + lam, sig_d, {"sensor_delay": int(best_delay)}))

    # H9: diagonal autoregression of the acceleration residual after the best static mean is removed.
    resid = delta - delta[sl].mean(axis=0, keepdims=True)
    if n > n_hold + 12:
        y_ar = resid[10:]
        cols = [resid[10 - lag : n - lag] for lag in (1, 2, 5, 10)]
        # scalar coefficients per channel, fit on the fit region only
        d9 = np.zeros_like(delta)
        coefs = []
        for ch in range(3):
            reg_ar = np.column_stack([c[:, ch] for c in cols])
            # rows whose time index is still inside the fit slice
            # y_ar index 0 corresponds to time 10
            fit_rows = [i for i in range(len(y_ar)) if (10 + i) < (n - n_hold)]
            hold_ok = len(fit_rows) > 8
            if not hold_ok:
                coefs.append(np.zeros(4))
                continue
            coef_ar, _ = _ls(reg_ar[fit_rows], y_ar[fit_rows, ch])
            coefs.append(coef_ar)
            d9[10:, ch] = reg_ar @ coef_ar
        pred = pack(d9, zero_r)
        loss = float(np.sum((t_ho - pred[ho]) ** 2))
        fits.append(HypothesisFit("H9", loss, 4, loss + 4 * lam, float(np.std(resid[sl])), {"ar": [c.tolist() for c in coefs]}))
    else:
        fits.append(HypothesisFit("H9", loss0, 4, loss0 + 4 * lam, 0.0, {}))

    return fits
