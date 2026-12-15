"""Pitch-error recovery on the registered controllers.

The registered files scored absolute pitch against a zero reference. This run
scores pitch against the attitude the reference acceleration requires.
It does not replace results/registered or the recorded NO-GO.
"""

import csv
import json

import numpy as np

from delta.config import RESULTS, TEST_SEEDS
from delta.controller import Gains
from experiments.rollout import rollout, s1_schedule

# B4 is omitted. Its registered runs diverged, and the residual implementation was
# corrected after those runs. Re-simulating it would no longer be the registered controller.
MODES = ("delta", "b0", "b1", "b3", "b5", "b6")


def _mean_ci(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(0)
    boots = np.array([rng.choice(finite, size=len(finite), replace=True).mean() for _ in range(2000)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": float(finite.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(finite))}


def main() -> None:
    calib = json.loads((RESULTS / "registered" / "calibration.json").read_text(encoding="utf-8"))
    gains = Gains(**calib["gains"])
    registered = list(csv.DictReader((RESULTS / "registered" / "s1_per_seed.csv").open(encoding="utf-8")))
    reg = {(row["mode"], int(row["seed"])): row for row in registered}
    rows = []
    for mode in MODES:
        for seed in TEST_SEEDS:
            result = rollout(mode, seed, s1_schedule, calib, gains, duration=20.0, switch=10.0)
            prior = reg[(mode, seed)]
            if abs(result.rmse_a - float(prior["rmse_a"])) > 1e-9 or abs(result.rmse_b - float(prior["rmse_b"])) > 1e-9:
                raise SystemExit(f"Position RMSE moved for {mode} seed {seed}. This run must not change tracking.")
            rows.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "rmse_a": result.rmse_a,
                    "rmse_b": result.rmse_b,
                    "pitch_error_b": result.pitch_b,
                    "recovery_time": result.recovery_time,
                    "recovered": int(result.recovered),
                    "diverged": int(result.diverged),
                }
            )
            print(f"{mode} {seed} recovered {result.recovered} t {result.recovery_time}", flush=True)
    # B2 is the same observer as B1.
    for row in list(rows):
        if row["mode"] == "b1":
            copy = dict(row)
            copy["mode"] = "b2"
            rows.append(copy)
    summary = {}
    for mode in sorted({row["mode"] for row in rows}):
        subset = [row for row in rows if row["mode"] == mode]
        summary[mode] = {
            "recovered_rate": float(np.mean([row["recovered"] for row in subset])),
            "recovery_time_recovered_only": _mean_ci([row["recovery_time"] for row in subset if row["recovered"]]),
            "pitch_error_b": _mean_ci([row["pitch_error_b"] for row in subset]),
        }
    payload = {
        "label": "Corrected pitch-error recovery. Not the registered gate. Position RMSE matches results/registered.",
        "definition": "Pitch error is the absolute difference from the pitch required by the reference acceleration. Recovery is position error below 0.05 m and that pitch error below 3 degrees for 2 s.",
        "summary": summary,
    }
    out_csv = RESULTS / "s1_recovery_corrected.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "s1_recovery_corrected.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
