"""DELTA — Physical AI Lab."""

import base64
import csv
import io
import json

import numpy as np
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from delta.config import FIGURES, G, I, M, RESULTS
from delta.controller import Gains
from delta.live import Flight
from delta.scenarios import SCENARIOS, SCENARIO_BY_KEY, apply_scenario, scenario_events_text
from experiments.oracle import matched_write

DEFAULT_MODE = "b1"
MODES = [
    ("b1", "Disturbance observer (default)"),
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
SHORT_LABEL = {
    "b1": "Disturbance observer",
    "b0": "Fixed nominal",
    "b5": "Architectural wrench",
    "b3": "Recursive least squares",
    "b4_linear": "Linear residual",
    "b4_mlp": "Neural residual",
    "delta": "Delta (rejected)",
    "b6": "Oracle reference",
}
COLOR_A = "#5cc8ff"
COLOR_B = "#f2a65a"
SCENE_FIELDS = (
    "wind_x",
    "wind_z",
    "torque",
    "payload",
    "motor",
    "bias",
    "noise_scale",
    "sensor_delay",
    "act_delay",
    "reference_mode",
    "target",
    "schedule",
)
MANUAL_FIELDS = ("wind_x", "wind_z", "torque", "payload", "motor", "bias", "noise_scale", "sensor_delay", "act_delay")
CAMERA_PRESETS = {
    "Three-quarter": (140.0, -16.0, 0.95),
    "Side (planar view)": (90.0, -4.0, 1.05),
    "Front": (180.0, -10.0, 1.00),
    "Top oblique": (135.0, -48.0, 1.20),
}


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


@st.cache_data(show_spinner=False)
def load_calib() -> tuple[dict, Gains]:
    path = RESULTS / "calibration.json"
    if not path.exists():
        calib = _default_calib()
        return calib, Gains()
    calib = json.loads(path.read_text(encoding="utf-8"))
    return calib, Gains(**calib["gains"])


def _new_flight(mode: str, seed: int, calib: dict, gains: Gains, backend: str) -> Flight:
    flight = Flight(mode, seed, calib, gains, oracle=_oracle if mode == "b6" else None)
    flight.backend = backend
    flight.scenario = None
    flight.reset()
    return flight


def _scene_of(flight: Flight) -> dict:
    return {name: getattr(flight, name) for name in SCENE_FIELDS}


def _apply_scene(flight: Flight, scene: dict) -> None:
    for name, value in scene.items():
        setattr(flight, name, value)
    flight.scenario = None


def _rebuild(calib, gains, mode_a: str, mode_b: str, backend: str, seed: int, scenario_key: str | None, scene: dict | None = None) -> None:
    st.session_state.primary = _new_flight(mode_a, seed, calib, gains, backend)
    st.session_state.compare = _new_flight(mode_b, seed, calib, gains, backend)
    if scenario_key:
        for flight in (st.session_state.primary, st.session_state.compare):
            apply_scenario(SCENARIO_BY_KEY[scenario_key], flight)
    elif scene:
        for flight in (st.session_state.primary, st.session_state.compare):
            _apply_scene(flight, scene)
    st.session_state.scenario = scenario_key
    st.session_state.scrub = 0
    st.session_state.running = False


def _ensure(calib, gains) -> None:
    if "primary" not in st.session_state:
        st.session_state.backend = "mujoco"
        st.session_state.seed = 0
        st.session_state.speed = 2
        st.session_state.benchmark_mode = False
        _rebuild(calib, gains, DEFAULT_MODE, "b0", "mujoco", 0, "trajectory")
        st.session_state.running = False


# ---------------------------------------------------------------- rendering


def _render_vehicle(flight: Flight, scrub: int | None) -> np.ndarray | None:
    plant = flight.plant
    if not hasattr(plant, "render"):
        return None
    cam = st.session_state
    saved = None
    hist = flight.history
    if scrub is not None and hist["x"] and scrub < len(hist["x"]) - 1:
        saved = (plant.data.qpos.copy(), list(plant.trail), list(plant.ref_trail))
        plant.data.qpos[:] = [hist["x"][scrub], hist["z"][scrub], hist["phi"][scrub]]
        plant.trail = list(zip(list(hist["x"])[: scrub + 1], list(hist["z"])[: scrub + 1]))
        plant.ref_trail = list(zip(list(hist["rx"])[: scrub + 1], list(hist["rz"])[: scrub + 1]))
    try:
        return plant.render(
            720,
            440,
            azimuth=cam.cam_azimuth,
            elevation=cam.cam_elevation,
            distance=cam.cam_distance,
            trails=cam.show_trails,
            follow=cam.cam_follow,
        )
    finally:
        if saved is not None:
            plant.data.qpos[:] = saved[0]
            plant.trail, plant.ref_trail = saved[1], saved[2]


def _arm(x, z, phi, length=0.16):
    dx = length * np.cos(phi)
    dz = length * np.sin(phi)
    return [x - dx, x + dx], [z - dz, z + dz]


def workspace(primary: Flight, compare: Flight, index: int | None) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(y0=-0.05, y1=0.0, line_width=0, fillcolor="rgba(90,98,104,0.45)")
    hist = primary.history
    n = len(hist["rx"])
    i = n - 1 if index is None else int(np.clip(index, 0, max(n - 1, 0)))
    if n:
        fig.add_trace(go.Scatter(x=list(hist["rx"])[: i + 1], y=list(hist["rz"])[: i + 1], mode="lines", line=dict(color="rgba(250,204,80,0.55)", width=1.5, dash="dot"), name="target path"))
        tx, tz = hist["rx"][i], hist["rz"][i]
    else:
        tx, tz = primary.target
    fig.add_trace(go.Scatter(x=[tx], y=[tz], mode="markers", marker=dict(symbol="x", size=12, color="#facc50", line=dict(width=2)), name="target"))
    for flight, color, tag in ((primary, COLOR_A, "A"), (compare, COLOR_B, "B")):
        h = flight.history
        if h["x"]:
            j = len(h["x"]) - 1 if index is None else int(np.clip(index, 0, len(h["x"]) - 1))
            x, z, phi = h["x"][j], h["z"][j], h["phi"][j]
            fig.add_trace(go.Scatter(x=list(h["x"])[: j + 1], y=list(h["z"])[: j + 1], mode="lines", line=dict(color=color, width=1.6), name=f"{tag}: {SHORT_LABEL[flight.mode]} path"))
        else:
            pose = flight.pose()
            x, z, phi = pose["x"], pose["z"], pose["phi"]
        xs_arm, zs_arm = _arm(x, z, phi)
        fig.add_trace(go.Scatter(x=xs_arm, y=zs_arm, mode="lines+markers", line=dict(color=color, width=7), marker=dict(size=10, color=color), name=f"{tag}: {SHORT_LABEL[flight.mode]}"))
    fig.update_layout(
        height=330,
        margin=dict(l=8, r=8, t=30, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#141a21",
        font=dict(color="#e7e2d8", size=11),
        xaxis=dict(title="x (m)", gridcolor="#2a333c", zerolinecolor="#2a333c", range=[-1.2, 1.2]),
        yaxis=dict(title="z (m)", gridcolor="#2a333c", zerolinecolor="#2a333c", range=[-0.05, 1.7]),
        legend=dict(orientation="h", y=-0.22, font=dict(size=10)),
        title=dict(text="Planar map · click to place a hover target (hover mode, paused)", font=dict(size=12)),
    )
    return fig


def _series(flight: Flight, key: str, index: int | None):
    values = list(flight.history[key])
    if index is not None:
        values = values[: index + 1]
    return values


def error_chart(primary: Flight, compare: Flight, index: int | None) -> go.Figure:
    fig = go.Figure()
    for flight, color, tag in ((primary, COLOR_A, "A"), (compare, COLOR_B, "B")):
        t = _series(flight, "t", index)
        fig.add_trace(go.Scatter(x=t, y=_series(flight, "pos_err", index), mode="lines", line=dict(color=color, width=1.6), name=f"{tag} position error (m)"))
        fig.add_trace(go.Scatter(x=t, y=np.rad2deg(_series(flight, "pitch_err", index)), mode="lines", line=dict(color=color, width=1.2, dash="dot"), name=f"{tag} pitch error (deg)"))
    fig.add_hline(y=0.05, line=dict(color="rgba(255,255,255,0.25)", dash="dash"))
    fig.update_layout(**_chart_layout("Tracking error", "time (s)"))
    return fig


def residual_chart(primary: Flight, compare: Flight, index: int | None) -> go.Figure:
    fig = go.Figure()
    for flight, color, tag in ((primary, COLOR_A, "A"), (compare, COLOR_B, "B")):
        t = _series(flight, "t", index)
        fig.add_trace(go.Scatter(x=t, y=_series(flight, "res_z", index), mode="lines", line=dict(color=color, width=1.5), name=f"{tag} vertical residual (m/s²)"))
        fig.add_trace(go.Scatter(x=t, y=_series(flight, "comp_z", index), mode="lines", line=dict(color=color, width=1.2, dash="dash"), name=f"{tag} vertical compensation"))
        fig.add_trace(go.Scatter(x=t, y=_series(flight, "res_x", index), mode="lines", line=dict(color=color, width=1.0, dash="dot"), name=f"{tag} horizontal residual (m/s²)"))
    fig.update_layout(**_chart_layout("Prediction residual and applied compensation", "time (s)"))
    return fig


def effort_chart(primary: Flight, compare: Flight, index: int | None) -> go.Figure:
    fig = go.Figure()
    for flight, color, tag in ((primary, COLOR_A, "A"), (compare, COLOR_B, "B")):
        t = _series(flight, "t", index)
        fig.add_trace(go.Scatter(x=t, y=_series(flight, "u1", index), mode="lines", line=dict(color=color, width=1.4), name=f"{tag} motor 1"))
        fig.add_trace(go.Scatter(x=t, y=_series(flight, "u2", index), mode="lines", line=dict(color=color, width=1.2, dash="dot"), name=f"{tag} motor 2"))
    fig.update_layout(**_chart_layout("Motor commands", "time (s)"))
    return fig


def _chart_layout(title: str, xtitle: str) -> dict:
    return dict(
        height=250,
        margin=dict(l=8, r=8, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#141a21",
        font=dict(color="#e7e2d8", size=11),
        xaxis=dict(title=xtitle, gridcolor="#2a333c"),
        yaxis=dict(gridcolor="#2a333c"),
        legend=dict(orientation="h", y=1.18, font=dict(size=10)),
        title=dict(text=title, font=dict(size=12)),
    )


# ---------------------------------------------------------------- telemetry


def _summary(flight: Flight) -> dict:
    h = flight.history
    n = len(h["t"])
    if n == 0:
        return {"rmse": float("nan"), "effort": float("nan"), "peak": float("nan")}
    pos = np.asarray(h["pos_err"], dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(pos**2))),
        "effort": float(np.mean(np.asarray(h["effort"], dtype=float))),
        "peak": float(np.max(pos)),
    }


def _status(flight: Flight) -> str:
    if flight.diverged:
        return "DIVERGED"
    if not flight.history["t"]:
        return "ready"
    pos = flight.history["pos_err"][-1]
    return "tracking" if pos < 0.05 else "recovering"


def vehicle_card(flight: Flight, tag: str, color: str) -> None:
    h = flight.history
    s = _summary(flight)
    st.markdown(
        f"<div class='vcard' style='border-left:4px solid {color}'><b>Vehicle {tag}</b> · {SHORT_LABEL[flight.mode]}"
        f" · <span class='status'>{_status(flight)}</span> · physics: {flight.backend}</div>",
        unsafe_allow_html=True,
    )
    if not h["t"]:
        st.caption("Press Start to run the simulation.")
        return
    c = st.columns(4)
    c[0].metric("Position error", f"{h['pos_err'][-1]:.3f} m")
    c[1].metric("Pitch error", f"{np.rad2deg(h['pitch_err'][-1]):.2f}°")
    c[2].metric("RMSE so far", f"{s['rmse']:.3f} m")
    c[3].metric("Recovery", "—" if flight.recover_t is None else f"{flight.recover_t:.2f} s")
    c = st.columns(4)
    c[0].metric("Control effort", f"{h['effort'][-1]:.3f}")
    c[1].metric("Motors u1 / u2", f"{h['u1'][-1]:.2f} / {h['u2'][-1]:.2f}")
    c[2].metric("Prediction residual", f"{h['pred_err'][-1]:.3f}")
    sat = 100.0 * flight.sat_steps / max(flight.steps, 1)
    c[3].metric("Saturation", f"{sat:.1f} %")


def intelligence_panel(flight: Flight, tag: str) -> None:
    mon = flight.monitor()
    pose = flight.pose()
    xhat = np.asarray(flight.est.xhat if flight.est.xhat is not None else np.zeros(6), dtype=float)
    y = np.asarray(flight.y, dtype=float)
    st.markdown(f"**Vehicle {tag} · {SHORT_LABEL[flight.mode]}**")
    rows = [
        {"quantity": "state prediction x, z (m), pitch (deg)", "value": f"{xhat[0]:+.4f}, {xhat[1]:.4f}, {np.rad2deg(xhat[2]):+.2f}"},
        {"quantity": "observed state x, z (m), pitch (deg)", "value": f"{y[0]:+.4f}, {y[1]:.4f}, {np.rad2deg(y[2]):+.2f}"},
        {"quantity": "true state x, z (m), pitch (deg)", "value": f"{pose['x']:+.4f}, {pose['z']:.4f}, {np.rad2deg(pose['phi']):+.2f}"},
        {"quantity": "prediction residual ax, az (m/s²), angular (rad/s²)", "value": ", ".join(f"{v:+.3f}" for v in np.asarray(mon["delta"], dtype=float))},
        {"quantity": "observer innovation x, z (m), pitch (rad)", "value": ", ".join(f"{v:+.4f}" for v in np.asarray(mon["rho"], dtype=float)[:3])},
        {"quantity": "disturbance compensation ax, az, angular", "value": ", ".join(f"{v:+.3f}" for v in np.asarray(mon["compensator"], dtype=float))},
        {"quantity": "decision / equivalence", "value": f"{mon['decision']} / {mon['equivalence']}"},
        {"quantity": "adaptation action", "value": str(mon["action"])},
    ]
    theta = mon.get("theta", {})
    rows.append(
        {
            "quantity": "parameter estimate m (kg), I, alpha1, alpha2",
            "value": f"{theta.get('m', float('nan')):.4f}, {theta.get('inertia', float('nan')):.2e}, {theta.get('alpha1', float('nan')):.3f}, {theta.get('alpha2', float('nan')):.3f}",
        }
    )
    if flight.mode == "delta":
        scores = mon.get("scores", {})
        ordered = sorted(scores.items(), key=lambda item: item[1])[:4]
        rows.append({"quantity": "candidate explanations (lowest score first)", "value": ", ".join(f"{k}: {v:.3f}" for k, v in ordered) or "—"})
        rows.append({"quantity": "ambiguous attribution", "value": str(mon.get("ambiguous"))})
        rows.append({"quantity": "excitation / sigma_min threshold", "value": f"{mon.get('excitation', 0.0):.4f} / {mon.get('sigma_min', 0.0):.4f}"})
        rows.append({"quantity": "last structured write", "value": str(mon.get("last_write"))})
        rows.append({"quantity": "probe withheld", "value": str(mon.get("probe_withheld"))})
    st.dataframe(rows, width="stretch", hide_index=True)
    if flight.events_log:
        st.caption("Decision changes: " + " → ".join(f"{t:.2f}s {label}" for t, label in flight.events_log[-6:]))


def comparison_table(primary: Flight, compare: Flight) -> None:
    rows = []
    for flight, tag in ((primary, "A"), (compare, "B")):
        s = _summary(flight)
        rows.append(
            {
                "vehicle": tag,
                "controller": SHORT_LABEL[flight.mode],
                "position RMSE (m)": None if np.isnan(s["rmse"]) else round(s["rmse"], 4),
                "peak error (m)": None if np.isnan(s["peak"]) else round(s["peak"], 4),
                "mean control effort": None if np.isnan(s["effort"]) else round(s["effort"], 4),
                "recovery (s)": None if flight.recover_t is None else round(flight.recover_t, 2),
                "diverged": bool(flight.diverged),
                "simulated time (s)": round(flight.t, 2),
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)


def _recording_csv(primary: Flight, compare: Flight) -> str:
    buffer = io.StringIO()
    fields = [
        "vehicle", "controller", "backend", "t", "x", "z", "phi", "target_x", "target_z", "pos_err", "pitch_err",
        "pred_x", "pred_z", "pred_phi", "obs_x", "obs_z", "obs_phi", "res_x", "res_z", "res_phi",
        "comp_x", "comp_z", "comp_phi", "u1", "u2", "thrust", "effort", "decision",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for flight, name in ((primary, "A"), (compare, "B")):
        n = len(flight.history["t"])
        for i in range(n):
            row = {"vehicle": name, "controller": flight.mode, "backend": flight.backend}
            for key in fields[3:]:
                row[key] = flight.history[{"target_x": "rx", "target_z": "rz"}.get(key, key)][i]
            writer.writerow(row)
    return buffer.getvalue()


# ---------------------------------------------------------------- controls


SLIDER_KEYS = {
    "torque": "sl_torque",
    "payload": "sl_payload",
    "motor": "sl_motor",
    "noise_scale": "sl_noise",
    "bias": "sl_bias",
    "sensor_delay": "sl_sensor_delay",
    "act_delay": "sl_act_delay",
}


def _sync_slider(key: str, value) -> None:
    """Show the flight value unless the user moved this slider on the previous run."""
    restore = st.session_state.get("slider_restore", {})
    if key in restore:
        if key in st.session_state and st.session_state[key] == st.session_state.get("slider_prev", {}).get(key):
            st.session_state[key] = restore[key]
        restore.pop(key, None)
    shadow = st.session_state.setdefault("slider_shadow", {})
    if key not in st.session_state or shadow.get(key) != value:
        st.session_state[key] = value
        # What the browser showed before this programmatic update. A browser rerun that was
        # already in flight can still send that older value back.
        st.session_state.setdefault("slider_prev", {})[key] = shadow.get(key)
    shadow[key] = value


def _slider_changed(key: str, value) -> bool:
    prev = st.session_state.get("slider_prev", {})
    stale = key in prev and st.session_state[key] == prev[key] and st.session_state[key] != value
    if stale:
        # The widget already exists on this run, so its state cannot be reassigned now.
        # Correct the display on the next run, before the widget is created.
        st.session_state.setdefault("slider_restore", {})[key] = value
    if stale:
        # Ignore the stale echo: keep the flight value and the shadow that matches it.
        st.session_state["slider_shadow"][key] = value
        return False
    changed = st.session_state[key] != value
    st.session_state["slider_shadow"][key] = st.session_state[key]
    return changed


def _manual_override(primary: Flight, compare: Flight) -> None:
    for flight in (primary, compare):
        flight.schedule = None
    st.session_state.scenario = None
    st.session_state.scenario_generation = int(st.session_state.get("scenario_generation", 0)) + 1


def controls(calib, gains) -> None:
    primary: Flight = st.session_state.primary
    compare: Flight = st.session_state.compare

    st.markdown("##### Simulation")
    c1, c2, c3 = st.columns(3)
    if c1.button("▶ Start", width="stretch", key="btn_start"):
        st.session_state.running = True
    if c2.button("❚❚ Pause", width="stretch", key="btn_pause"):
        st.session_state.running = False
    if c3.button("↺ Reset", width="stretch", key="btn_reset"):
        _rebuild(calib, gains, primary.mode, compare.mode, primary.backend, primary.seed, st.session_state.scenario, _scene_of(primary))
        st.rerun()
    st.session_state.speed = st.select_slider("Speed (simulation steps per frame)", options=[1, 2, 4, 8, 16], value=st.session_state.speed)

    titles = [s.title for s in SCENARIOS]
    current_title = SCENARIO_BY_KEY[st.session_state.scenario].title if st.session_state.scenario else None
    # A manual disturbance change bumps the generation, which gives the selectbox a new identity and clears it.
    generation = int(st.session_state.get("scenario_generation", 0))
    chosen = st.selectbox(
        "Demonstration scenario",
        titles,
        index=titles.index(current_title) if current_title in titles else None,
        key=f"scenario_select_{generation}",
        placeholder="Manual disturbance settings",
    )
    if chosen and chosen != current_title:
        scenario = next(s for s in SCENARIOS if s.title == chosen)
        mode_a, mode_b = scenario.pair if scenario.pair else (primary.mode, compare.mode)
        if "b6" in (mode_a, mode_b) and not st.session_state.benchmark_mode:
            mode_a, mode_b = DEFAULT_MODE, "b0"
        _rebuild(calib, gains, mode_a, mode_b, primary.backend, primary.seed, scenario.key)
        st.rerun()
    if st.session_state.scenario:
        scenario = SCENARIO_BY_KEY[st.session_state.scenario]
        st.caption(scenario.description)
        for line in scenario_events_text(scenario):
            st.caption("· " + line)

    backend = st.radio("Physics engine", ["mujoco", "analytical"], horizontal=True, index=0 if primary.backend == "mujoco" else 1, format_func=lambda b: "MuJoCo" if b == "mujoco" else "Analytical")
    if backend != primary.backend:
        st.session_state.backend = backend
        _rebuild(calib, gains, primary.mode, compare.mode, backend, primary.seed, st.session_state.scenario, _scene_of(primary))
        st.rerun()

    st.session_state.benchmark_mode = st.toggle("Benchmark mode (allow the oracle reference)", value=st.session_state.benchmark_mode)
    ids = MODE_IDS if st.session_state.benchmark_mode else [m for m in MODE_IDS if m != "b6"]
    if primary.mode not in ids or compare.mode not in ids:
        _rebuild(calib, gains, primary.mode if primary.mode in ids else DEFAULT_MODE, compare.mode if compare.mode in ids else "b0", primary.backend, primary.seed, st.session_state.scenario, _scene_of(primary))
        st.rerun()
    mode = st.selectbox("Vehicle A controller", ids, index=ids.index(primary.mode), format_func=lambda item: MODE_LABEL[item])
    other = st.selectbox("Vehicle B controller", ids, index=ids.index(compare.mode), format_func=lambda item: MODE_LABEL[item])
    if mode != primary.mode or other != compare.mode:
        _rebuild(calib, gains, mode, other, primary.backend, primary.seed, st.session_state.scenario, _scene_of(primary))
        st.rerun()

    seed = st.number_input("Noise seed", min_value=0, max_value=99, value=int(primary.seed), step=1)
    if int(seed) != primary.seed:
        st.session_state.seed = int(seed)
        _rebuild(calib, gains, primary.mode, compare.mode, primary.backend, int(seed), st.session_state.scenario, _scene_of(primary))
        st.rerun()

    with st.expander("Camera and view", expanded=False):
        preset = st.selectbox("Camera preset", list(CAMERA_PRESETS), index=0)
        if st.session_state.get("cam_preset") != preset:
            st.session_state.cam_preset = preset
            az, el, dist = CAMERA_PRESETS[preset]
            st.session_state.cam_azimuth, st.session_state.cam_elevation, st.session_state.cam_distance = az, el, dist
        st.session_state.cam_azimuth = st.slider("Azimuth (deg)", 0.0, 360.0, float(st.session_state.cam_azimuth), 5.0)
        st.session_state.cam_elevation = st.slider("Elevation (deg)", -80.0, 0.0, float(st.session_state.cam_elevation), 2.0)
        st.session_state.cam_distance = st.slider("Distance (m)", 0.6, 4.0, float(st.session_state.cam_distance), 0.05)
        st.session_state.cam_follow = st.toggle("Camera follows vehicle", value=st.session_state.cam_follow)
        st.session_state.show_trails = st.toggle("Show trails", value=st.session_state.show_trails)

    st.markdown("##### Reference")
    hover = st.toggle("Hover at a fixed target", value=primary.reference_mode == "point")
    new_ref = "point" if hover else "figure8"
    if new_ref != primary.reference_mode:
        primary.reference_mode = new_ref
        compare.reference_mode = new_ref
    if primary.reference_mode == "point":
        tx, tz = st.columns(2)
        x = tx.number_input("Target x (m)", value=float(primary.target[0]), step=0.05, format="%.2f")
        z = tz.number_input("Target z (m)", value=float(primary.target[1]), step=0.05, format="%.2f")
        primary.target = (float(x), float(z))
        compare.target = primary.target

    st.markdown("##### Physical disturbances")
    st.caption("Both vehicles receive identical disturbances. Moving a slider switches off the scenario schedule.")
    before = {name: getattr(primary, name) for name in MANUAL_FIELDS}
    # On a freshly loaded page, the first full-app rerun (switching the physics engine)
    # made the browser send every disturbance slider back at its minimum. Those values
    # were taken as manual changes, so the flight got torque, mass, motor, noise and bias
    # at their minimum and both vehicles diverged at 0.14 s. A user moves one slider per
    # rerun, so all of them arriving at the minimum together, while the flight holds other
    # values, is that reset: show the flight values again and ignore the incoming ones.
    reset_signature = (
        ("wind_direction", -180.0, None),
        ("sl_torque", -0.002, float(primary.torque)),
        ("sl_payload", 0.020, float(primary.payload)),
        ("sl_motor", 0.30, float(primary.motor)),
        ("sl_noise", 0.0, float(primary.noise_scale)),
        ("sl_bias", -0.10, float(primary.bias)),
    )
    if all(key in st.session_state for key, _, _ in reset_signature) and all(
        abs(float(st.session_state[key]) - low) <= 1e-9 for key, low, _ in reset_signature
    ) and any(abs(held - low) > 1e-9 for _, low, held in reset_signature if held is not None):
        mag_now = float(np.hypot(primary.wind_x, primary.wind_z))
        st.session_state.wind_direction = (
            float(np.clip(round(float(np.rad2deg(np.arctan2(primary.wind_z, primary.wind_x))) / 5.0) * 5.0, -180.0, 180.0))
            if mag_now > 1e-9
            else 0.0
        )
        for field, key in SLIDER_KEYS.items():
            if key in st.session_state and field in ("torque", "payload", "motor", "noise_scale", "bias"):
                st.session_state[key] = getattr(primary, field)
        st.session_state.pop("slider_prev", None)
        st.session_state.pop("slider_restore", None)
    # The wind sliders are re-synchronised whenever the wind changed from somewhere else
    # (scenario schedule, reset, disturbance removal), so they never overwrite a scenario.
    mag = float(np.hypot(primary.wind_x, primary.wind_z))
    direction = float(np.rad2deg(np.arctan2(primary.wind_z, primary.wind_x))) if mag > 1e-9 else float(st.session_state.get("wind_direction", 0.0))
    synced = st.session_state.get("wind_synced")
    wind_prev = st.session_state.get("wind_slider_prev")
    external = synced is None or abs(synced[0] - primary.wind_x) > 1e-9 or abs(synced[1] - primary.wind_z) > 1e-9
    if external:
        # Remember what the browser was showing, so a stale value sent by a rerun that was
        # already in flight is not mistaken for the user moving the slider.
        wind_prev = (
            float(st.session_state["wind_strength"]) if "wind_strength" in st.session_state else None,
            float(st.session_state["wind_direction"]) if "wind_direction" in st.session_state else None,
        )
        st.session_state.wind_strength = float(np.clip(round(mag, 3), 0.0, 0.20))
        st.session_state.wind_direction = float(np.clip(round(direction / 5.0) * 5.0, -180.0, 180.0))
        st.session_state.wind_prev_runs = 0
    elif wind_prev is not None:
        runs = int(st.session_state.get("wind_prev_runs", 0)) + 1
        st.session_state.wind_prev_runs = runs
        if runs > 3:
            wind_prev = None
            st.session_state.wind_slider_prev = None
    restore_wind = st.session_state.pop("wind_restore", None)
    if restore_wind is not None and wind_prev is not None:
        if restore_wind[0] is not None and "wind_strength" in st.session_state and abs(float(st.session_state.wind_strength) - float(wind_prev[0] if wind_prev[0] is not None else 1e9)) <= 1e-9:
            st.session_state.wind_strength = restore_wind[0]
        if restore_wind[1] is not None and "wind_direction" in st.session_state and abs(float(st.session_state.wind_direction) - float(wind_prev[1] if wind_prev[1] is not None else 1e9)) <= 1e-9:
            st.session_state.wind_direction = restore_wind[1]
    strength = st.slider("Wind strength (N)", 0.0, 0.20, step=0.005, key="wind_strength")
    angle = st.slider("Wind direction (deg, 0 = +x, 90 = +z)", -180.0, 180.0, step=5.0, key="wind_direction")
    # Only a slider position that differs from the position matching the current wind is a user change.
    shown_strength = float(np.clip(round(mag, 3), 0.0, 0.20))
    shown_angle = float(np.clip(round(direction / 5.0) * 5.0, -180.0, 180.0))
    if wind_prev is not None:
        stale_strength = wind_prev[0] is not None and abs(float(strength) - wind_prev[0]) <= 1e-9 and abs(float(strength) - shown_strength) > 0.0026
        stale_angle = wind_prev[1] is not None and abs(float(angle) - wind_prev[1]) <= 1e-9 and abs(float(angle) - shown_angle) > 2.6
        if stale_strength:
            strength = shown_strength
            st.session_state.setdefault("wind_restore", [None, None])[0] = shown_strength
        if stale_angle:
            angle = shown_angle
            st.session_state.setdefault("wind_restore", [None, None])[1] = shown_angle
        if external:
            st.session_state.wind_slider_prev = wind_prev
    want = (float(strength * np.cos(np.deg2rad(angle))), float(strength * np.sin(np.deg2rad(angle))))
    # Half a slider step of tolerance: Streamlit snaps a stored value onto the step grid.
    if abs(float(strength) - shown_strength) > 0.0026 or (float(strength) > 0 and abs(float(angle) - shown_angle) > 2.6):
        primary.wind_x, primary.wind_z = want
    st.session_state.wind_synced = (float(primary.wind_x), float(primary.wind_z))
    specs = [
        ("torque", "External torque (N·m)", -0.002, 0.002, 0.0001, "%.4f", float),
        ("payload", "Vehicle + payload mass (kg)", 0.020, 0.075, 0.001, "%.3f", float),
        ("motor", "Motor effectiveness", 0.30, 1.0, 0.05, None, float),
        ("noise_scale", "Sensor noise (× nominal)", 0.0, 5.0, 0.1, None, float),
        ("bias", "Sensor bias on x and z (m)", -0.10, 0.10, 0.005, None, float),
        ("sensor_delay", "Sensor latency (steps of 10 ms)", 0, 8, 1, None, int),
        ("act_delay", "Actuation latency (steps of 10 ms)", 0, 8, 1, None, int),
    ]
    for field, label, lo, hi, step, fmt, cast in specs:
        key = SLIDER_KEYS[field]
        current = cast(getattr(primary, field))
        _sync_slider(key, current)
        kwargs = {"format": fmt} if fmt else {}
        st.slider(label, lo, hi, step=step, key=key, **kwargs)
        if _slider_changed(key, current):
            setattr(primary, field, cast(st.session_state[key]))
    after = {name: getattr(primary, name) for name in MANUAL_FIELDS}
    if any(before[k] != after[k] for k in MANUAL_FIELDS) and (primary.schedule is not None or compare.schedule is not None):
        _manual_override(primary, compare)
        st.rerun()
    if st.button("Remove all disturbances", width="stretch", key="btn_clear"):
        _manual_override(primary, compare)
        for flight in (primary, compare):
            flight.clear_disturbance()
        st.rerun()
    for name in MANUAL_FIELDS:
        setattr(compare, name, getattr(primary, name))
    st.caption(
        f"Active: wind ({primary.wind_x:+.3f}, {primary.wind_z:+.3f}) N · torque {primary.torque:+.4f} N·m · "
        f"mass {primary.payload:.3f} kg · motors {primary.motor:.2f} · sensor delay {primary.sensor_delay} · actuation delay {primary.act_delay} · t = {primary.t:.2f} s"
    )

    # An inline data link: the download button's cached media file was evicted by the
    # frequent live reruns, so clicking it returned 404.
    csv_b64 = base64.b64encode(_recording_csv(primary, compare).encode("utf-8")).decode("ascii")
    st.markdown(
        f'<a href="data:text/csv;charset=utf-8;base64,{csv_b64}" download="delta_recording.csv" '
        'style="display:block;text-align:center;padding:0.35rem 0.75rem;border:1px solid rgba(215,161,95,0.45);'
        'border-radius:0.5rem;color:inherit;text-decoration:none;">⬇ Export recording (CSV)</a>',
        unsafe_allow_html=True,
    )
    n = len(primary.history["t"])
    if n > 1 and not st.session_state.running:
        st.session_state.scrub = st.slider("Playback (sample)", 0, n - 1, min(int(st.session_state.scrub), n - 1))
    elif n > 1:
        st.session_state.scrub = n - 1


def _init_view_state() -> None:
    if "cam_azimuth" not in st.session_state:
        az, el, dist = CAMERA_PRESETS["Three-quarter"]
        st.session_state.cam_azimuth, st.session_state.cam_elevation, st.session_state.cam_distance = az, el, dist
        st.session_state.cam_preset = "Three-quarter"
        st.session_state.cam_follow = True
        st.session_state.show_trails = True


def live_page(calib, gains) -> None:
    _ensure(calib, gains)
    _init_view_state()
    view, side = st.columns([2.3, 1.0], gap="medium")
    with side:
        controls(calib, gains)
    primary: Flight = st.session_state.primary
    compare: Flight = st.session_state.compare
    scrub = None if st.session_state.running else int(st.session_state.scrub)
    with view:
        state = "running" if st.session_state.running else "paused"
        scenario = SCENARIO_BY_KEY[st.session_state.scenario].title if st.session_state.scenario else "manual settings"
        st.markdown(
            f"<div class='statusbar'>t = <b>{primary.t:.2f} s</b> · {state} · {scenario} · "
            f"A: {SHORT_LABEL[primary.mode]} · B: {SHORT_LABEL[compare.mode]}</div>",
            unsafe_allow_html=True,
        )
        if primary.backend == "mujoco":
            left, right = st.columns(2)
            for column, flight, tag, color in ((left, primary, "A", COLOR_A), (right, compare, "B", COLOR_B)):
                with column:
                    st.markdown(f"<div class='vlabel' style='color:{color}'>Vehicle {tag} · {SHORT_LABEL[flight.mode]}</div>", unsafe_allow_html=True)
                    try:
                        frame = _render_vehicle(flight, scrub)
                        buffer = io.BytesIO()
                        Image.fromarray(np.asarray(frame)).save(buffer, format="JPEG", quality=88)
                        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                        st.markdown(
                            f'<img src="data:image/jpeg;base64,{encoded}" style="width:100%;border-radius:6px;display:block"/>',
                            unsafe_allow_html=True,
                        )
                    except Exception as exc:
                        st.error(f"MuJoCo rendering failed: {exc}")
        else:
            st.info("Analytical physics is active. Switch to MuJoCo for the 3D view.")
        event = st.plotly_chart(workspace(primary, compare, scrub), width="stretch", on_select="rerun", key="workspace")
        points = []
        if event is not None and getattr(event, "selection", None) is not None:
            points = list(event.selection.points or [])
        if points and primary.reference_mode == "point" and not st.session_state.running:
            chosen = points[0]
            if "x" in chosen and "y" in chosen:
                target = (float(chosen["x"]), float(chosen["y"]))
                if target != tuple(primary.target):
                    primary.target = target
                    compare.target = target

        a, b = st.columns(2)
        with a:
            vehicle_card(primary, "A", COLOR_A)
        with b:
            vehicle_card(compare, "B", COLOR_B)

        tabs = st.tabs(["Comparison", "Tracking error", "Prediction residual", "Motor commands", "Physical intelligence monitor"])
        with tabs[0]:
            comparison_table(primary, compare)
        with tabs[1]:
            st.plotly_chart(error_chart(primary, compare, scrub), width="stretch", key="err")
        with tabs[2]:
            st.plotly_chart(residual_chart(primary, compare, scrub), width="stretch", key="res")
        with tabs[3]:
            st.plotly_chart(effort_chart(primary, compare, scrub), width="stretch", key="eff")
        with tabs[4]:
            ia, ib = st.columns(2)
            with ia:
                intelligence_panel(primary, "A")
            with ib:
                intelligence_panel(compare, "B")


@st.fragment(run_every="500ms")
def ticking(calib, gains) -> None:
    _ensure(calib, gains)
    if st.session_state.running:
        steps = int(st.session_state.speed)
        for _ in range(steps):
            st.session_state.primary.step()
            st.session_state.compare.step()
        st.session_state.scrub = max(len(st.session_state.primary.history["t"]) - 1, 0)
    live_page(calib, gains)


# ---------------------------------------------------------------- benchmark page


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
        st.info("No registered S1 file is on disk.")
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = payload["summary"]
    gate = payload["gate3"]
    st.write(f"Registered decision: **{payload['decision']}**. These numbers are the original test-seed evaluation (seeds 100–129).")
    rows = []
    for mode in ("b0", "b1", "b2", "b3", "b4_linear", "b4_mlp", "b5", "delta", "b6"):
        if mode not in summary:
            continue
        block = summary[mode]
        rows.append(
            {
                "controller": SHORT_LABEL.get(mode, mode),
                "stage A RMSE (m)": _ci(block["rmse_a"]),
                "stage B RMSE (m)": _ci(block["rmse_b"]),
                "registered recovery rate": f"{block['recovered_rate']:.2f}",
                "divergence": f"{block['divergence_rate']:.2f}",
                "false structured writes": _ci(block["false_write_rate"]),
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)
    st.write(
        f"Gate 3: beats both residual rows = {gate['beats_b4']}, beats the wrench baseline = {gate['beats_b5']}, "
        f"divergence no worse than the disturbance observer = {gate['divergence_ok']}. Passed = {gate['passed']}."
    )
    st.markdown("##### Why the registered recovery rate is zero for every controller")
    st.write(
        "The registered score measured pitch error as the absolute pitch. On the figure-eight the pitch that the "
        "reference acceleration requires exceeds 3° for part of every lap, so a vehicle tracking perfectly still failed "
        "the 3° recovery test. The registered numbers above are kept unchanged."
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
                    "controller": SHORT_LABEL.get(mode, mode),
                    "recovered": f"{block['recovered_rate']:.2f}",
                    "recovery when recovered (s)": _ci(block["recovery_time_recovered_only"]),
                    "stage B pitch error (rad)": _ci(block["pitch_error_b"]),
                }
            )
        st.dataframe(rec_rows, width="stretch", hide_index=True)
    notes = RESULTS / "recovery_and_residual_notes.json"
    if notes.exists():
        note = json.loads(notes.read_text(encoding="utf-8"))
        st.markdown("##### Why Delta recovery stays at zero, and why the residual controllers are absent")
        for line in note["explanations"]:
            st.write("· " + line)
        if note.get("calibration_seed_check"):
            st.caption(note["calibration_seed_check"]["label"])
            st.dataframe(note["calibration_seed_check"]["rows"], width="stretch", hide_index=True)
    diagnosis = RESULTS / "residual_diagnosis.json"
    if diagnosis.exists():
        note = json.loads(diagnosis.read_text(encoding="utf-8"))
        st.markdown("##### Residual controller diagnosis (calibration seeds 0–7)")
        st.write(note["conclusion"])
    for name in ("s1_stage_b_rmse.png", "s1_stage_a_rmse.png", "s1_false_writes.png", "s1_trajectories.png"):
        path = FIGURES / name
        if path.exists():
            st.image(str(path), caption=name, width="stretch")


STYLE = """
<style>
.block-container {padding-top: 0.8rem; padding-bottom: 1rem; max-width: 1700px;}
div[data-testid="stMetric"] {background: #1a2129; border: 1px solid #2c3640; padding: 0.35rem 0.55rem; border-radius: 6px;}
div[data-testid="stMetricValue"] {font-size: 1.15rem;}
.vcard {background:#161d25; padding: 0.4rem 0.6rem; border-radius: 6px; margin: 0.3rem 0;}
.vlabel {font-weight: 600; margin-bottom: 0.2rem;}
.statusbar {background:#161d25; border:1px solid #2c3640; padding: 0.35rem 0.7rem; border-radius: 6px; margin-bottom: 0.4rem;}
.status {color:#9fd3a8;}
h1 {font-size: 1.7rem !important; margin-bottom: 0.1rem;}
</style>
"""


def main() -> None:
    st.set_page_config(page_title="DELTA — Physical AI Lab", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("DELTA — Physical AI Lab")
    st.caption("Planar quadrotor experimentation: MuJoCo physics, interactive disturbances, side-by-side controller comparison.")
    gates = RESULTS / "registered" / "gates.json"
    if gates.exists() and json.loads(gates.read_text(encoding="utf-8")).get("decision") == "NO-GO":
        st.warning(
            "The disturbance observer is the default controller. "
            "Delta remains available as an experimental candidate: it failed the registered S1 gate (NO-GO) and is not a superior controller."
        )
    calib, gains = load_calib()
    page = st.radio("Section", ["Flight bench", "Registered benchmark"], horizontal=True, label_visibility="collapsed")
    if page == "Flight bench":
        ticking(calib, gains)
    else:
        benchmark_page()


main()
