"""Reproduce calibration, rank checks, and the S1 experiment."""

import csv
import json
import time

import numpy as np

from delta.config import RESULTS, TEST_SEEDS
from delta.controller import Gains
from experiments.calibrate import calibrate
from experiments.plots import write_s1_figures
from experiments.rank_checks import run as run_rank
from experiments.rollout import rollout, s1_schedule


MODES = ("delta", "b0", "b1", "b3", "b4_linear", "b4_mlp", "b5", "b6")


def _mean_ci(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    if len(arr) == 0:
        return {"mean": None, "lo": None, "hi": None}
    boots = np.empty(2000)
    for i in range(2000):
        boots[i] = rng.choice(arr, size=len(arr), replace=True).mean()
    lo, hi = np.quantile(boots, [0.025, 0.975])

    def _num(value: float):
        value = float(value)
        return value if np.isfinite(value) else None

    return {"mean": _num(arr.mean()), "lo": _num(lo), "hi": _num(hi)}


def _summarize(rows: list[dict]) -> dict:
    by = {}
    for mode in {r["mode"] for r in rows}:
        subset = [r for r in rows if r["mode"] == mode]
        by[mode] = {
            "rmse_a": _mean_ci([r["rmse_a"] for r in subset]),
            "rmse_b": _mean_ci([r["rmse_b"] for r in subset]),
            "pitch_b": _mean_ci([r["pitch_b"] for r in subset]),
            "recovery_time": _mean_ci([r["recovery_time"] for r in subset]),
            "recovered_rate": float(np.mean([r["recovered"] for r in subset])),
            "divergence_rate": float(np.mean([r["diverged"] for r in subset])),
            "false_write_rate": _mean_ci([r["false_write_rate"] for r in subset]),
            "probe_energy": _mean_ci([r["probe_energy"] for r in subset]),
            "control_effort": _mean_ci([r["control_effort"] for r in subset]),
        }
    # B2 is the same observer as B1. Copy the rows rather than inventing a second filter.
    if "b1" in by:
        cloned = []
        for row in rows:
            if row["mode"] == "b1":
                copy = dict(row)
                copy["mode"] = "b2"
                cloned.append(copy)
        rows.extend(cloned)
        by["b2"] = json.loads(json.dumps(by["b1"]))
    return by


def _gate3(summary: dict) -> dict:
    delta = summary["delta"]["rmse_b"]["mean"]
    b4l = summary["b4_linear"]["rmse_b"]["mean"]
    b4n = summary["b4_mlp"]["rmse_b"]["mean"]
    b5 = summary["b5"]["rmse_b"]["mean"]
    div_ok = summary["delta"]["divergence_rate"] <= summary["b1"]["divergence_rate"] + 1e-12
    lower_b4 = delta < b4l and delta < b4n
    lower_b5 = delta < b5
    return {
        "stage_b_rmse_delta": delta,
        "stage_b_rmse_b4_linear": b4l,
        "stage_b_rmse_b4_mlp": b4n,
        "stage_b_rmse_b5": b5,
        "divergence_delta": summary["delta"]["divergence_rate"],
        "divergence_b1": summary["b1"]["divergence_rate"],
        "beats_b4": lower_b4,
        "beats_b5": lower_b5,
        "divergence_ok": div_ok,
        "passed": bool(lower_b4 and lower_b5 and div_ok),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("Rank checks", flush=True)
    rank = run_rank()
    print("rank passed" if rank["passed"] else "RANK CHECK FAILED", flush=True)
    print("Calibration (seeds 0-7 only)", flush=True)
    calib = calibrate()
    gains = Gains(**calib["gains"])
    print("nominal rmse", calib["nominal_rmse"], "tau", calib["tau_dob"], flush=True)
    rows = []
    for mode in MODES:
        for seed in TEST_SEEDS:
            result = rollout(mode, seed, s1_schedule, calib, gains, duration=20.0, switch=10.0, trace=(seed == TEST_SEEDS[0]))
            rows.append(
                {
                    "mode": result.mode,
                    "seed": result.seed,
                    "rmse_a": result.rmse_a,
                    "rmse_b": result.rmse_b,
                    "pitch_a": result.pitch_a,
                    "pitch_b": result.pitch_b,
                    "recovery_time": result.recovery_time,
                    "recovered": int(result.recovered),
                    "diverged": int(result.diverged),
                    "false_write_rate": result.false_write_rate,
                    "n_windows": result.n_windows,
                    "n_false_writes": result.n_false_writes,
                    "probe_energy": result.probe_energy,
                    "control_effort": result.control_effort,
                    "sat_fraction": result.sat_fraction,
                }
            )
            print(f"{mode} seed {seed} rmseB {result.rmse_b:.4f} div {result.diverged}", flush=True)
            if seed == TEST_SEEDS[0] and result.trace is not None:
                np.savez_compressed(
                    RESULTS / f"s1_trace_{mode}.npz",
                    x=result.trace["x"],
                    ref=result.trace["ref"],
                    delta=result.trace["delta"],
                )
    summary = _summarize(rows)
    gate = _gate3(summary)
    decision = "GO" if gate["passed"] else "NO-GO"
    payload = {
        "decision": decision,
        "gate3": gate,
        "summary": summary,
        "notes": {
            "b1_b2": "B2 uses the same disturbance observer as B1. Metrics are copied.",
            "b5": "B5 uses that same calibrated wrench filter and never writes mass, inertia, bias, or delay.",
            "remaining_protocol": "Isolated, combined, held-out, and MuJoCo runs are executed only if gate 3 passes.",
        },
        "elapsed_sec": time.time() - started,
    }
    fieldnames = list(rows[0].keys())
    with (RESULTS / "s1_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "s1_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULTS / "gates.json").write_text(
        json.dumps({"decision": decision, "gate3": gate, "gates_1_2_4_5": "not run" if not gate["passed"] else "pending"}, indent=2),
        encoding="utf-8",
    )
    write_s1_figures(rows, summary, gate, decision)
    print("DECISION", decision, flush=True)
    print(json.dumps(gate, indent=2), flush=True)


if __name__ == "__main__":
    main()
