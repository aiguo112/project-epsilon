"""DELTA — Physical Intelligence Lab."""

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from delta.config import FIGURES, I, M, RESULTS
from delta.controller import Gains
from delta.live import Flight
from experiments.oracle import matched_write

MODES = [
    ("delta", "Delta"),
    ("b0", "B0 fixed nominal"),
    ("b1", "B1 disturbance observer"),
    ("b2", "B2 same observer"),
    ("b3", "B3 recursive least squares"),
    ("b4_linear", "B4 linear residual"),
    ("b4_mlp", "B4 neural residual"),
    ("b5", "B5 architectural wrench"),
    ("b6", "B6 oracle reference"),
]
MODE_IDS = [item[0] for item in MODES]
MODE_LABEL = dict(MODES)


def _oracle(plant):
    return matched_write(plant.hidden())


def _default_calib() -> dict:
    return {
        "lambda": 1.0,
        "gamma": 0.5,
        "sigma_min": 0.0,
        "scales": [1, 1, 1, 0.02, 0.02, 0.02],
        "h0_loss": 1.0,
        "tau_dob": 0.4,
        "b3_forget": 0.995,
        "b4_lr": 0.05,
        "b4_decay": 0.001,
        "b4_mlp_lr": 0.05,
        "gains": Gains().as_dict(),
    }


def load_calib() -> tuple[dict, Gains, bool]:
    path = RESULTS / "calibration.json"
    if not path.exists():
        calib = _default_calib()
        return calib, Gains(), False
    calib = json.loads(path.read_text(encoding="utf-8"))
    return calib, Gains(**calib["gains"]), True


def load_decision() -> dict | None:
    path = RESULTS / "gates.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def banner(decision: dict | None) -> None:
    if decision is None:
        st.info("No experimental gate file is on disk yet. Run run_benchmark.bat to produce results/gates.json.")
        return
    if decision.get("decision") == "NO-GO":
        st.error(
            "Delta is an unsuccessful experimental candidate. "
            "On the pre-registered S1 endpoint it did not beat the generic residual baselines and the architectural wrench baseline. "
            "The controllers below are the ones that were tested."
        )
    elif decision.get("decision") == "GO":
        st.success("S1 gate 3 passed on the recorded test seeds. Isolated and combined runs are included only when that gate passes.")
    else:
        st.warning(f"Recorded decision: {decision.get('decision')}")


def _new_flight(mode: str, seed: int, calib: dict, gains: Gains) -> Flight:
    return Flight(mode, seed, calib, gains, oracle=_oracle if mode == "b6" else None)


def _ensure(calib, gains) -> None:
    if "primary" not in st.session_state:
        st.session_state.primary = _new_flight("delta", 0, calib, gains)
        st.session_state.compare = _new_flight("b1", 0, calib, gains)
        st.session_state.running = False
        st.session_state.speed = 4
        st.session_state.overlay = True


def _sync_disturbance(src: Flight, dst: Flight) -> None:
    for name in ("wind_x", "wind_z", "torque", "payload", "motor", "bias", "noise_scale", "sensor_delay", "act_delay"):
        setattr(dst, name, getattr(src, name))


def _arm(x, z, phi, length=0.16):
    dx = length * np.cos(phi)
    dz = length * np.sin(phi)
    return [x - dx, x + dx], [z - dz, z + dz]


def _vehicle_figure(primary: Flight, compare: Flight | None, overlay: bool) -> go.Figure:
    fig = go.Figure()
    series = [(primary, "#1f4b6e", MODE_LABEL[primary.mode])]
    if compare is not None:
        series.append((compare, "#b85c38", MODE_LABEL[compare.mode]))
    for flight, color, name in series:
        if len(flight.history["x"]):
            fig.add_trace(
                go.Scatter(
                    x=list(flight.history["x"]),
                    y=list(flight.history["z"]),
                    mode="lines",
                    line=dict(color=color, width=2),
                    name=f"{name} path",
                )
            )
        pose = flight.pose()
        xs, zs = _arm(pose["x"], pose["z"], pose["phi"])
        fig.add_trace(go.Scatter(x=xs, y=zs, mode="lines+markers", line=dict(color=color, width=6), marker=dict(size=12), name=name))
    if len(primary.history["rx"]):
        fig.add_trace(
            go.Scatter(
                x=list(primary.history["rx"]),
                y=list(primary.history["rz"]),
                mode="lines",
                line=dict(color="#222", width=1, dash="dot"),
                name="target",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[primary.history["rx"][-1]],
                y=[primary.history["rz"][-1]],
                mode="markers",
                marker=dict(symbol="x", size=12, color="#222"),
                name="target now",
            )
        )
    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="x (m)",
        yaxis_title="z (m)",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h"),
        title="Planar quadrotor",
    )
    if not overlay:
        fig.update_layout(title="Planar quadrotor (paths share this frame)")
    return fig


def _lines(flight: Flight, key: str, name: str, color: str) -> go.Scatter:
    return go.Scatter(x=list(flight.history["t"]), y=list(flight.history[key]), mode="lines", name=name, line=dict(color=color, width=2))


def render_live(primary: Flight, compare: Flight) -> None:
    left, right = st.columns([1.3, 1])
    with left:
        st.plotly_chart(_vehicle_figure(primary, compare if st.session_state.overlay else None, st.session_state.overlay), width="stretch")
        err = go.Figure()
        err.add_trace(_lines(primary, "pos_err", f"{MODE_LABEL[primary.mode]} position", "#1f4b6e"))
        err.add_trace(_lines(compare, "pos_err", f"{MODE_LABEL[compare.mode]} position", "#b85c38"))
        err.update_layout(height=240, margin=dict(l=10, r=10, t=30, b=10), title="Position error (m)", legend=dict(orientation="h"))
        st.plotly_chart(err, width="stretch")
    with right:
        mon = primary.monitor()
        st.subheader("Intelligence")
        c1, c2, c3 = st.columns(3)
        c1.metric("Decision", str(mon["decision"]))
        c2.metric("Ambiguous", "yes" if mon["ambiguous"] else "no")
        c3.metric("Action", str(mon["action"]))
        st.write(f"Equivalence class: `{mon['equivalence']}`")
        st.write(
            f"Excitation {mon['excitation']:.4g}  ·  sigma min {mon['sigma_min']:.4g}  ·  "
            f"probe withheld: {'yes' if mon['probe_withheld'] else 'no'}  ·  last structured write: {mon['last_write']}"
        )
        if mon["scores"]:
            names = list(mon["scores"].keys())
            fig = go.Figure(go.Bar(x=names, y=[mon["scores"][n] for n in names], marker_color="#1f4b6e"))
            fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10), title="Hypothesis scores (lower is better)", yaxis_title="score")
            st.plotly_chart(fig, width="stretch")
        theta = mon["theta"]
        st.write(
            f"m {theta['m']:.5f} kg · I {theta['I']:.3e} · α1 {theta['alpha1']:.3f} · α2 {theta['alpha2']:.3f} · "
            f"force ratio {theta['force_ratio']:.2f} · delays {theta['sensor_delay']}/{theta['act_delay']}"
        )
        comp = np.asarray(mon["compensator"], dtype=float)
        dob = np.asarray(mon["dob"], dtype=float)
        wrench = np.asarray(mon["wrench_hat"], dtype=float)
        st.write(f"Compensator {np.array2string(comp, precision=3)} · fallback {np.array2string(dob, precision=3)} · wrench estimate {np.array2string(wrench, precision=3)}")
        delta = np.asarray(mon["delta"], dtype=float)
        rho = np.asarray(mon["rho"], dtype=float)
        st.write(f"Acceleration residual {np.array2string(delta, precision=3)}")
        st.write(f"Measurement residual {np.array2string(rho, precision=3)}")
        st.subheader("Performance")
        p1, p2, p3, p4 = st.columns(4)
        pos = primary.history["pos_err"][-1] if primary.history["pos_err"] else 0.0
        pitch = primary.history["pitch_err"][-1] if primary.history["pitch_err"] else 0.0
        pred = primary.history["pred_err"][-1] if primary.history["pred_err"] else 0.0
        effort = primary.history["effort"][-1] if primary.history["effort"] else 0.0
        p1.metric("Position error", f"{pos:.3f} m")
        p2.metric("Pitch error", f"{np.rad2deg(pitch):.2f}°")
        p3.metric("Prediction error", f"{pred:.3f}")
        p4.metric("Control effort", f"{effort:.3f}")
        r1, r2, r3 = st.columns(3)
        r1.metric("Adaptation events", str(primary.events))
        r2.metric("Recovery time", "—" if primary.recover_t is None else f"{primary.recover_t:.2f} s")
        r3.metric("Diverged", "yes" if primary.diverged else "no")


def live_page(calib, gains, calibrated: bool) -> None:
    _ensure(calib, gains)
    if not calibrated:
        st.caption("Controller gains are the pre-calibration defaults until results/calibration.json exists.")
    top = st.columns([1, 1, 1, 1, 1.4, 1.4])
    if top[0].button("Start", width="stretch"):
        st.session_state.running = True
    if top[1].button("Pause", width="stretch"):
        st.session_state.running = False
    if top[2].button("Reset", width="stretch"):
        st.session_state.running = False
        st.session_state.primary.reset()
        st.session_state.compare.reset()
    speed = top[3].select_slider("Speed", options=[1, 2, 4, 8, 16], value=st.session_state.speed)
    st.session_state.speed = speed
    mode = top[4].selectbox("Controller", MODE_IDS, format_func=lambda m: MODE_LABEL[m], index=MODE_IDS.index(st.session_state.primary.mode))
    other = top[5].selectbox("Comparison", MODE_IDS, format_func=lambda m: MODE_LABEL[m], index=MODE_IDS.index(st.session_state.compare.mode))
    st.session_state.overlay = st.checkbox("Overlay comparison", value=st.session_state.overlay)
    if mode != st.session_state.primary.mode or other != st.session_state.compare.mode:
        seed = st.session_state.primary.seed
        disturbance = {name: getattr(st.session_state.primary, name) for name in ("wind_x", "wind_z", "torque", "payload", "motor", "bias", "noise_scale", "sensor_delay", "act_delay")}
        st.session_state.primary = _new_flight(mode, seed, calib, gains)
        st.session_state.compare = _new_flight(other, seed, calib, gains)
        for name, value in disturbance.items():
            setattr(st.session_state.primary, name, value)
            setattr(st.session_state.compare, name, value)

    st.subheader("Disturbances")
    d1, d2, d3, d4 = st.columns(4)
    primary = st.session_state.primary
    primary.wind_x = d1.slider("Wind force x (N)", -0.15, 0.15, float(primary.wind_x), 0.01)
    primary.wind_z = d2.slider("Wind force z (N)", -0.15, 0.15, float(primary.wind_z), 0.01)
    primary.torque = d3.slider("External torque (N·m)", -0.002, 0.002, float(primary.torque), 0.0001, format="%.4f")
    primary.payload = d4.slider("Payload mass (kg)", 0.02, 0.075, float(primary.payload), 0.001)
    e1, e2, e3, e4 = st.columns(4)
    primary.motor = e1.slider("Motor effectiveness", 0.3, 1.0, float(primary.motor), 0.05)
    primary.bias = e2.slider("Sensor bias (m)", -0.1, 0.1, float(primary.bias), 0.005)
    primary.noise_scale = e3.slider("Sensor noise scale", 0.0, 5.0, float(primary.noise_scale), 0.1)
    primary.sensor_delay = e4.slider("Sensor delay (steps)", 0, 5, int(primary.sensor_delay))
    f1, f2 = st.columns([1, 3])
    primary.act_delay = f1.slider("Actuation delay (steps)", 0, 5, int(primary.act_delay))
    if f2.button("Remove disturbance"):
        primary.clear_disturbance()
    _sync_disturbance(primary, st.session_state.compare)
    st.caption(
        f"Nominal mass {M:.3f} kg, inertia {I:.1e} kg·m². "
        "Both vehicles receive the same disturbance and the same noise seed. "
        "The drawing uses the plant record. The controller uses only the observation and its own residual."
    )
    render_live(st.session_state.primary, st.session_state.compare)


@st.fragment(run_every="100ms")
def ticking(calib, gains, calibrated: bool) -> None:
    _ensure(calib, gains)
    if st.session_state.running:
        for _ in range(int(st.session_state.speed)):
            st.session_state.primary.step()
            st.session_state.compare.step()
    live_page(calib, gains, calibrated)


def _ci(block: dict) -> str:
    if not block or block.get("mean") is None:
        return "—"
    mean = block["mean"]
    if mean != mean:
        return "—"
    return f"{mean:.4f} [{block['lo']:.4f}, {block['hi']:.4f}]"


def benchmark_page() -> None:
    summary_path = RESULTS / "s1_summary.json"
    if not summary_path.exists():
        st.info("No S1 results file. Run run_benchmark.bat. This page does not invent numbers.")
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    gate = payload["gate3"]
    st.write(f"Decision recorded in the result file: **{payload['decision']}**")
    rows = []
    for mode in MODE_IDS:
        if mode not in summary:
            continue
        block = summary[mode]
        rows.append(
            {
                "controller": MODE_LABEL[mode],
                "stage A RMSE (m)": _ci(block["rmse_a"]),
                "stage B RMSE (m)": _ci(block["rmse_b"]),
                "recovery (s)": _ci(block["recovery_time"]),
                "recovered": f"{block['recovered_rate']:.2f}",
                "divergence": f"{block['divergence_rate']:.2f}",
                "false structured writes": _ci(block["false_write_rate"]),
            }
        )
    st.dataframe(rows, width="stretch")
    st.write(
        f"Gate 3: beats both B4 rows = {gate['beats_b4']}, beats B5 = {gate['beats_b5']}, "
        f"divergence no worse than B1 = {gate['divergence_ok']}. Passed = {gate['passed']}."
    )
    st.caption(payload["notes"]["b1_b2"] + " " + payload["notes"]["b5"] + " " + payload["notes"]["remaining_protocol"])
    per_seed = RESULTS / "s1_per_seed.csv"
    if per_seed.exists():
        import pandas as pd

        frame = pd.read_csv(per_seed)
        st.write(f"Per-seed rows: {len(frame)}")
        with st.expander("Per-seed table"):
            st.dataframe(frame, width="stretch")
    for name in ("s1_stage_b_rmse.png", "s1_stage_a_rmse.png", "s1_false_writes.png", "s1_trajectories.png"):
        path = FIGURES / name
        if path.exists():
            st.image(str(path), caption=name)


def main() -> None:
    st.set_page_config(page_title="DELTA — Physical Intelligence Lab", layout="wide")
    st.title("DELTA — Physical Intelligence Lab")
    decision = load_decision()
    banner(decision)
    calib, gains, calibrated = load_calib()
    page = st.radio("Section", ["Live simulation", "Benchmark results"], horizontal=True)
    if page == "Live simulation":
        ticking(calib, gains, calibrated)
    else:
        benchmark_page()


if __name__ == "__main__":
    main()
else:
    main()
