"""Demonstration scenarios for the live lab.

Each scenario sets the reference and a time schedule of physical disturbances on a
Flight. The schedule only changes plant-side quantities (wind, torque, payload,
motor effectiveness, sensor noise, bias and latency). It never touches a controller.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from delta.config import G, M, WRENCH_Z_FRACTION

NOMINAL = {
    "wind_x": 0.0,
    "wind_z": 0.0,
    "torque": 0.0,
    "payload": float(M),
    "motor": 1.0,
    "bias": 0.0,
    "noise_scale": 1.0,
    "sensor_delay": 0,
    "act_delay": 0,
}

S1_WIND_Z = WRENCH_Z_FRACTION * M * G


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    description: str
    reference: str = "figure8"
    target: tuple[float, float] = (0.0, 1.0)
    events: tuple[tuple[float, dict], ...] = field(default_factory=tuple)
    pair: tuple[str, str] | None = None
    start_at_rest: bool = False


def _at(t: float, events) -> dict:
    values = dict(NOMINAL)
    for start, change in events:
        if t >= start:
            values.update(change)
    return values


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "hover",
        "1 · Stable hovering",
        "Start at rest at (0, 1.0) m and hold that point with no disturbance.",
        reference="point",
        start_at_rest=True,
    ),
    Scenario(
        "trajectory",
        "2 · Trajectory following",
        "Track the figure-eight reference with no disturbance.",
    ),
    Scenario(
        "gust",
        "3 · Sudden wind gust",
        "A horizontal gust of 0.10 N starts at 3 s and ends at 4.5 s.",
        events=((3.0, {"wind_x": 0.10}), (4.5, {"wind_x": 0.0})),
    ),
    Scenario(
        "wind_removal",
        "4 · Constant wind followed by removal",
        "A vertical wind of 25% of the vehicle weight starts at 2 s and is removed at 8 s.",
        events=((2.0, {"wind_z": S1_WIND_Z}), (8.0, {"wind_z": 0.0})),
    ),
    Scenario(
        "payload",
        "5 · Payload change",
        "The mass increases from 0.030 kg to 0.042 kg at 3 s and returns to 0.030 kg at 9 s.",
        events=((3.0, {"payload": 0.042}), (9.0, {"payload": float(M)})),
    ),
    Scenario(
        "motor_loss",
        "6 · Motor effectiveness loss",
        "Both motors drop to 65% effectiveness at 3 s.",
        events=((3.0, {"motor": 0.65}),),
    ),
    Scenario(
        "sensor_latency",
        "7 · Sensor latency",
        "Sensor delay of 3 steps (30 ms), actuation delay of 2 steps and triple sensor noise from 2 s.",
        events=((2.0, {"sensor_delay": 3, "act_delay": 2, "noise_scale": 3.0}),),
    ),
    Scenario(
        "combined",
        "8 · Combined disturbances",
        "Crosswind 0.06 N and payload 0.039 kg from 2 s, motor effectiveness 0.75 from 5 s, sensor bias 0.02 m from 7 s.",
        events=(
            (2.0, {"wind_x": 0.06, "payload": 0.039}),
            (5.0, {"motor": 0.75}),
            (7.0, {"bias": 0.02}),
        ),
    ),
    Scenario(
        "challenge",
        "9 · Controller comparison challenge",
        "Vertical wind of 25% of weight from 2 s, removed at 10 s, with a 0.08 N gust at 6–7 s. "
        "Vehicle A starts on the disturbance observer and vehicle B on the Delta candidate.",
        events=(
            (2.0, {"wind_z": S1_WIND_Z}),
            (6.0, {"wind_x": 0.08}),
            (7.0, {"wind_x": 0.0}),
            (10.0, {"wind_z": 0.0}),
        ),
        pair=("b1", "delta"),
    ),
)

SCENARIO_BY_KEY = {s.key: s for s in SCENARIOS}
TITLES = {s.title: s.key for s in SCENARIOS}


def make_schedule(scenario: Scenario) -> Callable:
    def schedule(flight) -> None:
        values = _at(float(flight.t), scenario.events)
        for name, value in values.items():
            setattr(flight, name, value)

    return schedule


def apply_scenario(scenario: Scenario, flight) -> None:
    flight.reference_mode = scenario.reference
    flight.target = tuple(scenario.target)
    for name, value in NOMINAL.items():
        setattr(flight, name, value)
    flight.schedule = make_schedule(scenario) if scenario.events else None
    flight.scenario = scenario.key
    flight.start_at_rest = bool(scenario.start_at_rest)
    flight.reset()
    flight.reference_mode = scenario.reference
    flight.target = tuple(scenario.target)
    flight.schedule = make_schedule(scenario) if scenario.events else None
    flight.scenario = scenario.key


def scenario_events_text(scenario: Scenario) -> list[str]:
    lines = []
    for start, change in scenario.events:
        parts = []
        for name, value in change.items():
            parts.append(f"{name} = {value:.4g}" if isinstance(value, float) else f"{name} = {value}")
        lines.append(f"t = {start:.1f} s: " + ", ".join(parts))
    return lines
