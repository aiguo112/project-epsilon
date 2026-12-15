"""Rank checks required before any closed-loop claim."""

import json

import numpy as np

from delta.config import G, I, K, L_ARM, M, RESULTS
from delta.dynamics import nominal_accel, rk4_step


def scalar_kernel() -> dict:
    a, b = 0.8, 0.4
    u = np.array([0.2, -0.5, 1.1, 0.0])
    d, c = 0.3, -0.2
    x = 0.0
    rs = []
    for ui in u:
        y = x + c
        x = a * x + b * ui + d
        y_next = x + c
        rs.append(y_next - (a * y + b * ui))
    r_ref = np.array(rs)
    residuals = []
    for s in np.linspace(-1.0, 1.0, 7):
        d2, c2 = d + (a - 1.0) * s, c + s
        x = 0.0
        row = []
        for ui in u:
            y = x + c2
            x = a * x + b * ui + d2
            y_next = x + c2
            row.append(y_next - (a * y + b * ui))
        residuals.append(np.max(np.abs(np.array(row) - r_ref)))
    return {"max_abs_deviation": float(np.max(residuals)), "passed": bool(np.max(residuals) < 1e-9)}


def thrust_mass_slope() -> dict:
    """Same α/m produces the same vertical slope; α and m are not separate."""
    phis = np.linspace(-0.2, 0.2, 11)
    thrusts = np.linspace(0.4 * M * G, 1.4 * M * G, 11)

    def slope(alpha, mass):
        rows_t, rows_a = [], []
        for phi in phis:
            for thrust in thrusts:
                az = (alpha * thrust / mass) * np.cos(phi) - G
                rows_t.append(thrust * np.cos(phi))
                rows_a.append(az + G)
        t = np.array(rows_t)
        a = np.array(rows_a)
        return float(np.dot(t, a) / np.dot(t, t))

    s_alpha = slope(0.7, M)
    s_mass = slope(1.0, M / 0.7)
    s_other = slope(0.7, M * 1.4)
    return {
        "slope_shared_alpha": s_alpha,
        "slope_equivalent_mass": s_mass,
        "slope_different_ratio": s_other,
        "equivalent_abs_diff": abs(s_alpha - s_mass),
        "distinct_abs_diff": abs(s_alpha - s_other),
        "passed": abs(s_alpha - s_mass) < 1e-9 and abs(s_alpha - s_other) > 1e-3,
    }


def multiplicative_versus_additive() -> dict:
    """Two thrust levels separate a gain from an additive wrench. One level does not."""
    mass = M
    base = M * G

    def residual(thrust, alpha, wrench):
        return (alpha * thrust / mass) - G + wrench / mass - ((thrust / mass) - G)

    levels = np.array([0.8 * base, 1.2 * base])
    gain = np.array([residual(t, 0.8, 0.0) for t in levels])
    add = np.array([residual(t, 1.0, 0.15 * base) for t in levels])
    # Columns: constant and thrust. Rank of the pair of explanations.
    mat = np.column_stack([np.ones(2), levels])
    rank_two = int(np.linalg.matrix_rank(mat, tol=1e-8))
    rank_one = int(np.linalg.matrix_rank(np.ones((1, 2)), tol=1e-8))
    # At a single thrust, gain error and wrench are one number.
    single = np.array([residual(base, 0.85, 0.0), residual(base, 1.0, (0.85 - 1.0) * base)])
    return {
        "rank_two_thrusts": rank_two,
        "rank_one_thrust": rank_one,
        "single_level_abs_diff": float(abs(single[0] - single[1])),
        "gain_varies_with_thrust": float(np.std(gain)),
        "additive_varies_with_thrust": float(np.std(add)),
        "passed": rank_two == 2 and abs(single[0] - single[1]) < 1e-9 and np.std(gain) > np.std(add),
    }


def nominal_predict_matches_plant() -> dict:
    x = np.array([0.0, 1.0, 0.05, 0.0, 0.0, 0.1])
    u = np.array([0.55, 0.45])
    nxt = rk4_step(x, K * u.sum(), L_ARM * K * (u[0] - u[1]), M, I, np.zeros(3))
    # One RK4 step is the plant when alpha=1 and the wrench is zero.
    # The acceleration map is not itself a state transition; compare accelerations.
    a = nominal_accel(x[2], u, M, I, (1.0, 1.0), K, L_ARM)
    # Finite difference of a noise-free velocity after the step, versus the map, is not identical
    # under RK4, but the map must reproduce the continuous derivative at this state.
    from delta.dynamics import derivatives

    deriv = derivatives(x, K * u.sum(), L_ARM * K * (u[0] - u[1]), M, I, np.zeros(3))
    err = float(np.max(np.abs(deriv[3:6] - a)))
    return {"accel_abs_err": err, "state_step_norm": float(np.linalg.norm(nxt - x)), "passed": err < 1e-9}


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def run() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {
        "scalar_kernel": scalar_kernel(),
        "thrust_mass_slope": thrust_mass_slope(),
        "multiplicative_versus_additive": multiplicative_versus_additive(),
        "nominal_accel_matches_derivative": nominal_predict_matches_plant(),
    }
    report["passed"] = all(block["passed"] for block in report.values() if isinstance(block, dict))
    report = _plain(report)
    (RESULTS / "rank_checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
