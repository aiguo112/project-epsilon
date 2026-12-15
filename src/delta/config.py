"""Frozen physical constants and paths. Gains and gates are calibration outputs."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

H = 0.01
G = 9.81
M = 0.030
I = 2.0e-5
L_ARM = 0.046
K = M * G  # each motor at u=1 produces one vehicle weight
U_MIN = 0.0
U_MAX = 1.0

# Full-state observation noise. Fixed before any test seed is drawn.
NOISE_STD = np.array([0.002, 0.002, 0.002, 0.015, 0.015, 0.020])

# Nominal injections named by the protocol. Not tuned on test outcomes.
WRENCH_Z_FRACTION = 0.25
MASS_SCALE = 1.4
ALPHA_SHARED = 0.7
ALPHA_ASYM = 0.6
BIAS_POS = 0.05
BIAS_PITCH = 0.03
DELAY_SAMPLES = 3
LAG_TAU = 0.08

WINDOW = 200
HOP = 100
HOLD_FRAC = 0.25
DELAY_SET = (1, 2, 3, 5)
LAG_SET = (0.04, 0.08, 0.12)

# Forgetting per scored window. Design constants, not test-tuned.
BETA_WRENCH = 0.55
BETA_RATIO = 0.20
BETA_BIAS = 0.30
BETA_DECAY = 0.35

OBS_ACCEL_TAU = 0.04
OBS_GAIN = np.array([0.35, 0.35, 0.45, 0.50, 0.50, 0.50])

PROBE_FREQ = (0.5, 3.0)
PROBE_COLLECTIVE = 0.025  # 5% of hover thrust, in command units on each motor
PROBE_DIFF = 0.025
PROBE_PITCH_LIMIT = np.deg2rad(12.0)
PROBE_ALT_LIMIT = 0.15

THETA_M_MIN = 0.4 * M
THETA_M_MAX = 2.5 * M
THETA_I_MIN = 0.4 * I
THETA_I_MAX = 2.5 * I

CALIBRATION_SEEDS = tuple(range(0, 8))
TEST_SEEDS = tuple(range(100, 130))
S1_DURATION = 20.0
SWITCH_TIME = 10.0

# Correction limits already enforced by the thrust and attitude command clips.
COMP_ACCEL_LIMIT = 8.0
COMP_ANG_LIMIT = 80.0

# Divergence and recovery, pre-registered.
DIVERGE_PITCH = np.deg2rad(45.0)
DIVERGE_POS = 2.0
RECOVER_POS = 0.05
RECOVER_PITCH = np.deg2rad(3.0)
RECOVER_HOLD = 2.0
