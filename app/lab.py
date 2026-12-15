"""DELTA — Physical AI Lab."""

import csv
import io
import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from delta.config import FIGURES, G, I, M, RESULTS, WRENCH_Z_FRACTION
from delta.controller import Gains
from delta.live import Flight
from experiments.oracle import matched_write

MODES = [
    ("b1", "Disturbance observer"),
    ("b0", "Fixed nominal"),
    ("b5", "Architectural wrench"),
    ("b3", "Recursive least squares"),
    ("b4_linear", "Linear residual"),
    ("b4_mlp", "Neural residual"),
    ("delta", "Delta (rejected)"),
    ("b6", "Oracle reference"),
]
MODE_IDS = [item[0] for item in MODES]
MODE_LABEL = dict(MODES)
PRESETS = ("Figure-eight", "Hover", "S1 wrench", "Crosswind", "Heavy payload", "Motor wear", "Sensor lag")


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


def load_calib() -> tuple[dict, Gains]:
    path = RESULTS / "calibration.json"
    if not path.exists():
        calib = _default_calib()
        return calib, Gains()
    calib = json.loads(path.read_text(encoding="utf-8"))
    return calib, Gains(**calib["gains"])


def load_registered() -> dict | None:
    path = RESULTS / "registered" / "gates.json"
    if not path.exists():
        path = RESULTS / "gates.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _s1(flight: Flight) -> None:
    flight.wind_z = WRENCH_Z_FRACTION * M * G if flight.t < 10.0 else 0.0


def apply_preset(name: str, flight: Flight) -> None:
    flight.schedule = None
    flight.reference_mode = "figure8"
    flight.target = (0.0, 1.0)
    flight.wind_x = 0.0
    flight.wind_z = 0.0
    flight.torque = 0.0
    flight.payload = float(M)
    flight.motor = 1.0
    flight.bias = 0.0
    flight.noise_scale = 1.0
    flight.sensor_delay = 0
    flight.act_delay = 0
    if name == "Hover":
        flight.reference_mode = "point"
    elif name == "S1 wrench":
        flight.schedule = _s1
    elif name == "Crosswind":
        flight.wind_x = 0.08
    elif name == "Heavy payload":
        flight.payload = 0.042
    elif name == "Motor wear":
        flight.motor = 0.65
    elif name == "Sensor lag":
        flight.noise_scale = 3.0
        flight.sensor_delay = 3
        flight.act_delay = 2


def _new_flight(mode: str, seed: int, calib: dict, gains: Gains, backend: str) -> Flight:
    flight = Flight(mode, seed, calib, gains, oracle=_oracle if mode == "b6" else None)
    flight.backend = backend
    flight.reset()
    return flight


def _copy_scene(src: Flight, dst: Flight) -> None:
    dst.reference_mode = src.reference_mode
    dst.target = tuple(src.target)
    dst.schedule = src.schedule
    for name in ("wind_x", "wind_z", "torque", "payload", "motor", "bias", "noise_scale", "sensor_delay", "act_delay"):
        setattr(dst, name, getattr(src, name))


def _arm(x, z, phi, length=0.16):
    dx = length * np.cos(phi)
    dz = length * np.sin(phi)
    return [x - dx, x + dx], [z - dz, z + dz]


def _sample(flight: Flight, index: int | None):
    hist = flight.history
    if not hist["x"]:
        pose = flight.pose()
        return pose["x"], pose["z"], pose["phi"], [], []
    i = len(hist["x"]) - 1 if index is None else int(np.clip(index, 0, len(hist["x"]) - 1))
    return hist["x"][i], hist["z"][i], hist["phi"][i], list(hist["x"])[: i + 1], list(hist["z"])[: i + 1]


def workspace(primary: Flight, compare: Flight, index: int | None) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=0.02, line_width=0, fillcolor="rgba(90,98,104,0.35)")
    target = primary.target if primary.reference_mode == "point" else None
    if target is None and primary.history["rx"]:
        i = len(primary.history["rx"]) - 1 if index is None else int(np.clip(index, 0, len(primary.history["rx"]) - 1))
        tx, tz = primary.history["rx"][i], primary.history["rz"][i]
        fig.add_trace(go.Scatter(x=list(primary.history["rx"])[: i + 1], y=list(primary.history["rz"])[: i + 1], mode="lines", line=dict(color="rgba(215,161,95,0.45)", width=1, dash="dot"), name="target path"))
    else:
        tx, tz = primary.target
    fig.add_trace(go.Scatter(x=[tx], y=[tz], mode="markers", marker=dict(symbol="circle-open", size=16, color="#d7a15f", line_width=2), name="target"))
    colors = ("#8fb8d6", "#d7a15f")
    for flight, color in ((primary, colors[0]), (compare, colors[1])):
        x, z, phi, xs, zs = _sample(flight, index)
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=zs, mode="lines", line=dict(color=color, width=1.5), name=MODE_LABEL[flight.mode] + " trail"))
        xs_arm, zs_arm = _arm(x, z, phi)
        fig.add_trace(go.Scatter(x=xs_arm, y=zs_arm, mode="lines+markers", line=dict(color=color, width=8), marker=dict(size=11, color=color, line=dict(color="#1a120c", width=1)), name=MODE_LABEL[flight.mode]))
    fig.update_layout(
        height=560,
        margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="#101418",
        plot_bgcolor="#171d24",
        font=dict(color="#e7e2d8", size=12),
        xaxis=dict(title="x (m)", gridcolor="#2a333c", zerolinecolor="#2a333c", range=[-1.3, 1.3]),
        yaxis=dict(title="z (m)", gridcolor="#2a333c", zerolinecolor="#2a333c", scaleanchor="x", scaleratio=1, range=[-0.05, 1.8]),
        legend=dict(orientation="h", y=1.08),
        title=dict(text="Planar workspace", font=dict(size=14)),
    )
    return fig


def _telemetry(flight: Flight) -> None:
    hist = flight.history
    if not hist["t"]:
        st.caption("No samples yet.")
        return
    st.markdown(f"**{MODE_LABEL[flight.mode]}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Position", f"{hist['pos_err'][-1]:.3f} m")
    c2.metric("Pitch error", f"{np.rad2deg(hist['pitch_err'][-1]):.2f}°")
    c3.metric("Thrust", f"{hist['thrust'][-1]:.3f} N")
    c4.metric("Motors", f"{hist['u1'][-1]:.2f} / {hist['u2'][-1]:.2f}")
    pose = flight.pose()
    mon = flight.monitor()
    comp = np.asarray(mon["compensator"], dtype=float)
    st.caption(
        f"x {pose['x']:+.3f} m   z {pose['z']:.3f} m   pitch {np.rad2deg(pose['phi']):+.1f}°   "
        f"compensator [{comp[0]:+.2f}, {comp[1]:+.2f}, {comp[2]:+.2f}]   "
        f"recovery {'—' if flight.recover_t is None else f'{flight.recover_t:.2f} s'}   "
        f"{'diverged' if flight.diverged else 'in flight'}"
    )
    if flight.mode == "delta":
        st.caption(f"Delta state: {mon['decision']} · {mon['equivalence']} · {mon['action']}. This method failed the registered S1 gate.")


def _recording_csv(primary: Flight, compare: Flight) -> str:
    buffer = io.StringIO()
    fields = ["vehicle", "t", "x", "z", "phi", "target_x", "target_z", "pos_err", "pitch_err", "u1", "u2", "thrust", "effort"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for flight, name in ((primary, "A"), (compare, "B")):
        n = len(flight.history["t"])
        for i in range(n):
            writer.writerow(
                {
                    "vehicle": name,
                    "t": flight.history["t"][i],
                    "x": flight.history["x"][i],
                    "z": flight.history["z"][i],
                    "phi": flight.history["phi"][i],
                    "target_x": flight.history["rx"][i],
                    "target_z": flight.history["rz"][i],
                    "pos_err": flight.history["pos_err"][i],
                    "pitch_err": flight.history["pitch_err"][i],
                    "u1": flight.history["u1"][i],
                    "u2": flight.history["u2"][i],
                    "thrust": flight.history["thrust"][i],
                    "effort": flight.history["effort"][i],
                }
            )
    return buffer.getvalue()


def _ensure(calib, gains) -> None:
    if "primary" not in st.session_state:
        st.session_state.backend = "mujoco"
        st.session_state.primary = _new_flight("b1", 0, calib, gains, st.session_state.backend)
        st.session_state.compare = _new_flight("delta", 0, calib, gains, st.session_state.backend)
        st.session_state.running = False
        st.session_state.speed = 4
        st.session_state.preset = "Figure-eight"
        st.session_state.scrub = 0


def _render_pair(primary: Flight, compare: Flight, scrub: int | None) -> None:
    if primary.backend == "mujoco" and hasattr(primary.plant, "render"):
        left, right = st.columns(2)
        for column, flight in ((left, primary), (right, compare)):
            with column:
                st.caption(MODE_LABEL[flight.mode])
                frame = flight.plant.render(640, 360)
                st.image(frame, width="stretch")
    index = None if scrub is None else scrub
    event = st.plotly_chart(workspace(primary, compare, index), width="stretch", on_select="rerun", key="workspace")
    points = []
    if event is not None and getattr(event, "selection", None) is not None:
        points = list(event.selection.points or [])
    if points and primary.reference_mode == "point" and not st.session_state.running:
        chosen = points[0]
        primary.target = (float(chosen["x"]), float(chosen["y"]))
        compare.target = primary.target


def controls(primary: Flight, compare: Flight, calib, gains) -> None:
    st.markdown("##### Flight")
    c1, c2, c3 = st.columns(3)
    if c1.button("Start", width="stretch"):
        st.session_state.running = True
    if c2.button("Pause", width="stretch"):
        st.session_state.running = False
    if c3.button("Reset", width="stretch"):
        st.session_state.running = False
        preset = st.session_state.preset
        backend = primary.backend
        mode_a, mode_b = primary.mode, compare.mode
        seed = primary.seed
        st.session_state.primary = _new_flight(mode_a, seed, calib, gains, backend)
        st.session_state.compare = _new_flight(mode_b, seed, calib, gains, backend)
        apply_preset(preset, st.session_state.primary)
        _copy_scene(st.session_state.primary, st.session_state.compare)
        st.session_state.scrub = 0
        return
    st.session_state.speed = st.select_slider("Speed", options=[1, 2, 4, 8, 16], value=st.session_state.speed)
    backend = st.radio("Physics", ["mujoco", "analytical"], horizontal=True, index=0 if primary.backend == "mujoco" else 1)
    if backend != primary.backend:
        st.session_state.running = False
        st.session_state.backend = backend
        preset = st.session_state.preset
        st.session_state.primary = _new_flight(primary.mode, primary.seed, calib, gains, backend)
        st.session_state.compare = _new_flight(compare.mode, compare.seed, calib, gains, backend)
        apply_preset(preset, st.session_state.primary)
        _copy_scene(st.session_state.primary, st.session_state.compare)
        return
    mode = st.selectbox("Vehicle A", MODE_IDS, index=MODE_IDS.index(primary.mode), format_func=lambda item: MODE_LABEL[item])
    other = st.selectbox("Vehicle B", MODE_IDS, index=MODE_IDS.index(compare.mode), format_func=lambda item: MODE_LABEL[item])
    if mode != primary.mode or other != compare.mode:
        st.session_state.running = False
        scene = {name: getattr(primary, name) for name in ("wind_x", "wind_z", "torque", "payload", "motor", "bias", "noise_scale", "sensor_delay", "act_delay", "reference_mode", "target", "schedule")}
        st.session_state.primary = _new_flight(mode, primary.seed, calib, gains, primary.backend)
        st.session_state.compare = _new_flight(other, primary.seed, calib, gains, primary.backend)
        for name, value in scene.items():
            setattr(st.session_state.primary, name, value)
            setattr(st.session_state.compare, name, value)
        return
    preset = st.selectbox("Preset", PRESETS, index=PRESETS.index(st.session_state.preset))
    if preset != st.session_state.preset:
        st.session_state.preset = preset
        apply_preset(preset, primary)
        _copy_scene(primary, compare)
    st.markdown("##### Disturbance")
    primary.reference_mode = "point" if st.toggle("Click or set a hover target", value=primary.reference_mode == "point") else "figure8"
    if primary.reference_mode == "point":
        tx, tz = st.columns(2)
        x = tx.number_input("Target x", value=float(primary.target[0]), step=0.05, format="%.2f")
        z = tz.number_input("Target z", value=float(primary.target[1]), step=0.05, format="%.2f")
        primary.target = (float(x), float(z))
    primary.wind_x = st.slider("Wind x (N)", -0.15, 0.15, float(primary.wind_x), 0.01)
    primary.wind_z = st.slider("Wind z (N)", -0.15, 0.15, float(primary.wind_z), 0.01)
    primary.torque = st.slider("External torque (N·m)", -0.002, 0.002, float(primary.torque), 0.0001, format="%.4f")
    primary.payload = st.slider("Payload mass (kg)", 0.02, 0.075, float(primary.payload), 0.001)
    primary.motor = st.slider("Motor effectiveness", 0.3, 1.0, float(primary.motor), 0.05)
    primary.bias = st.slider("Sensor bias (m)", -0.1, 0.1, float(primary.bias), 0.005)
    primary.noise_scale = st.slider("Sensor noise", 0.0, 5.0, float(primary.noise_scale), 0.1)
    primary.sensor_delay = st.slider("Sensor delay (steps)", 0, 5, int(primary.sensor_delay))
    primary.act_delay = st.slider("Actuation delay (steps)", 0, 5, int(primary.act_delay))
    _copy_scene(primary, compare)
    st.download_button("Export recording (CSV)", data=_recording_csv(primary, compare), file_name="delta_recording.csv", mime="text/csv", width="stretch")
    n = len(primary.history["t"])
    if n > 1 and not st.session_state.running:
        st.session_state.scrub = st.slider("Playback", 0, n - 1, min(st.session_state.scrub, n - 1))
    elif n > 1:
        st.session_state.scrub = n - 1


def live_page(calib, gains) -> None:
    _ensure(calib, gains)
    primary = st.session_state.primary
    compare = st.session_state.compare
    view, side = st.columns([1.7, 1.0])
    with side:
        controls(primary, compare, calib, gains)
        primary = st.session_state.primary
        compare = st.session_state.compare
    with view:
        scrub = None if st.session_state.running else st.session_state.scrub
        _render_pair(primary, compare, scrub)
    a, b = st.columns(2)
    with a:
        _telemetry(st.session_state.primary)
    with b:
        _telemetry(st.session_state.compare)


@st.fragment(run_every="120ms")
def ticking(calib, gains) -> None:
    _ensure(calib, gains)
    if st.session_state.running:
        for _ in range(int(st.session_state.speed)):
            st.session_state.primary.step()
            st.session_state.compare.step()
        st.session_state.scrub = max(len(st.session_state.primary.history["t"]) - 1, 0)
    live_page(calib, gains)


def _ci(block: dict) -> str:
    if not block or block.get("mean") is None:
        return "—"
    mean = block["mean"]
    if mean != mean:
        return "—"
    return f"{mean:.4f} [{block['lo']:.4f}, {block['hi']:.4f}]"


def benchmark_page() -> None:
    summary_path = RESULTS / "registered" / "s1_summary.json"
    if not summary_path.exists():
        summary_path = RESULTS / "s1_summary.json"
    if not summary_path.exists():
        st.info("No registered S1 file is on disk.")
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    gate = payload["gate3"]
    st.write(f"Registered decision: **{payload['decision']}**. These numbers are the original test-seed evaluation.")
    rows = []
    for mode in ("b0", "b1", "b2", "b3", "b4_linear", "b4_mlp", "b5", "delta", "b6"):
        if mode not in summary:
            continue
        block = summary[mode]
        rows.append(
            {
                "controller": MODE_LABEL.get(mode, mode),
                "stage A RMSE (m)": _ci(block["rmse_a"]),
                "stage B RMSE (m)": _ci(block["rmse_b"]),
                "divergence": f"{block['divergence_rate']:.2f}",
                "false structured writes": _ci(block["false_write_rate"]),
            }
        )
    st.dataframe(rows, width="stretch")
    st.write(
        f"Gate 3: beats both residual rows = {gate['beats_b4']}, beats the wrench baseline = {gate['beats_b5']}, "
        f"divergence no worse than the disturbance observer = {gate['divergence_ok']}. Passed = {gate['passed']}."
    )
    corrected = RESULTS / "s1_recovery_corrected.json"
    if corrected.exists():
        data = json.loads(corrected.read_text(encoding="utf-8"))
        st.markdown("##### Corrected pitch-error recovery")
        st.caption(data["definition"] + " " + data["label"])
        rec_rows = []
        for mode, block in data["summary"].items():
            rec_rows.append(
                {
                    "controller": MODE_LABEL.get(mode, mode),
                    "recovered": f"{block['recovered_rate']:.2f}",
                    "recovery when recovered (s)": _ci(block["recovery_time_recovered_only"]),
                    "stage B pitch error (rad)": _ci(block["pitch_error_b"]),
                }
            )
        st.dataframe(rec_rows, width="stretch")
    diagnosis = RESULTS / "residual_diagnosis.json"
    if diagnosis.exists():
        note = json.loads(diagnosis.read_text(encoding="utf-8"))
        st.markdown("##### Residual controller diagnosis")
        st.write(note["conclusion"])
    for name in ("s1_stage_b_rmse.png", "s1_stage_a_rmse.png", "s1_false_writes.png", "s1_trajectories.png"):
        path = FIGURES / name
        if path.exists():
            st.image(str(path), caption=name, width="stretch")


def main() -> None:
    st.set_page_config(page_title="DELTA — Physical AI Lab", layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.1rem; padding-bottom: 1rem;}
        div[data-testid="stMetric"] {background: #1a2129; border: 1px solid #2c3640; padding: 0.4rem 0.6rem; border-radius: 6px;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("DELTA — Physical AI Lab")
    decision = load_registered()
    if decision and decision.get("decision") == "NO-GO":
        st.warning(
            "The disturbance observer is the default controller. "
            "Delta remains available as an experimental candidate: it failed the registered S1 gate and is not a superior controller."
        )
    calib, gains = load_calib()
    page = st.radio("Section", ["Flight bench", "Registered benchmark"], horizontal=True, label_visibility="collapsed")
    if page == "Flight bench":
        ticking(calib, gains)
    else:
        benchmark_page()


if __name__ == "__main__":
    main()
else:
    main()
