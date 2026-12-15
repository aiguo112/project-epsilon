# Phase 00 — Experiment Protocol

Project Delta. Audit date: 2026-12-15. No trial in this document has been run.

This protocol specifies the method, the baselines, the leakage barrier, the conditions, and the metrics. Thresholds written here are pre-registered for a small planar quadrotor. They may be amended only in a dated note written before the test seeds are generated. They are not tuned on test outcomes, because there are no outcomes yet.

The method below is the conditional Phase 1 method. It is classical on purpose. [PHASE00_MATHEMATICAL_FORMULATION.md](PHASE00_MATHEMATICAL_FORMULATION.md) is the definition of the symbols.

## 1. Method

### 1.1 State prediction

Integrate the nominal planar model with the declared scheme (RK4 unless the config freezes Euler) and the current structured parameter \(\hat\theta\). Maintain the predictor state \(\bar x\) and the measurement residual \(\rho = y - \bar x\) before the correction. Also log the fused residual \(r\) that uses \(y\) as the predictor input. Attribution reads \((\rho, \Delta, r)\). The single-residual ablation reads only \(r\).

### 1.2 Residual extraction

On each window of length \(N_w\) (initial value 200 samples; sample time \(h = 0.01\,\mathrm{s}\), so the window is 2 s), build the regressor columns named by hypotheses H0–H9. Windows slide by \(N_w/2\). The first window of each trial is warmup and is not scored.

### 1.3 Temporal representation

The representation is a fixed set of columns, not an encoder network:

- a constant column;
- commanded collective thrust and differential thrust;
- the same commands delayed by each \(\delta\) in \(\{1, 2, 3, 5\}\);
- a one-step lag of the predicted thrust;
- vertical and angular acceleration estimates obtained from \(\bar x\), with the estimator declared in code;
- lagged process residuals at lags \(\{1, 2, 5, 10\}\) for the H9 test only, evaluated on a held-out suffix of the window.

No feature is a function of the ground-truth cause.

### 1.4 Discrepancy attribution

Fit each hypothesis by least squares with the parameter bounds in the config (positive mass ratio, effectiveness in \((0, 1]\), delays in the integer set). Score \(J_j = L_j + \lambda p_j\). Initial \(\lambda\) is the calibration-set residual variance of H0, so the penalty has the same units as \(L_j\). Declare the winner ambiguous if the margin to the second hypothesis is below \(\gamma\) or if the winner's regressor has smallest singular value below \(\sigma_{\min}\). Initial \(\gamma\) is \(0.05\) times the H0 calibration loss. Initial \(\sigma_{\min}\) is the 10th percentile of the singular values observed on calibration probes that were constructed to be exciting. Both numbers are frozen after calibration.

### 1.5 Selective adaptation

Apply the write rule in the formulation note. Structured writes use a forgetting factor \(\beta_j \in (0, 1)\) per hypothesis, frozen in the config, so a wrench estimate can move faster than a mass-ratio estimate. The write is a convex step toward the window estimate. It is not a gradient step through a network.

### 1.6 Closed-loop control

Outer loop: PD on \((p_x, p_z)\) to a desired acceleration. Inner loop: PD on pitch and pitch rate to the attitude that the desired acceleration requires, using the current \(\hat\theta\) only through the thrust-to-acceleration conversion. Differential thrust tracks the torque command. Saturation is identical for every method. Gains are tuned once on the nominal, undisturbed analytical twin and then frozen for every condition and every baseline.

A linear MPC may replace this cascade only if it is implemented before calibration and used for every baseline. Two controllers are not compared inside the same table.

### 1.7 Confidence and fallback

Ambiguous, H0, and H1 freeze \(\hat\theta\). Ambiguous and H9 also enable a discrete disturbance observer on the process residual. The observer state is added to the commanded wrench and is not copied into \(\hat m\), \(\hat I\), or \(\hat\alpha\). Observer bandwidth is frozen at calibration to the value that minimizes nominal tracking under a calibration sinusoid wrench, on calibration seeds only.

The probe is a sum of two sinusoids on collective thrust and two on differential thrust, frequencies \(\{0.5, 3\}\,\mathrm{Hz}\), amplitudes 5% of hover thrust and 5% of the maximum differential thrust. The probe is withheld when \(|\varphi| > 12^\circ\) or when the altitude error exceeds \(0.15\,\mathrm{m}\). Withheld probes are logged. Probe energy is a cost, not a free improvement.

### 1.8 Why this is not a neural method

The attribution problem on this plant is a rank problem in a library whose columns are known. A network that maps a residual window to seven labels would learn the simulator's labels, which is leakage, or would learn a smoother version of the same regression without the singular-value gate. Neural residual models remain in the study as the generic-adaptation baseline. They are justified there because the baselines they represent are neural [jiahao2023online, mei2025meta, yadav2026selective]. They are not justified as the attributor.

If, after the pre-registered conditions, H9 is the correct class on a large fraction of unmodeled-dynamics trials and the linear lagged test misses it, a later amendment may add one hidden-layer residual inside H9 only. That amendment is not Phase 1 by default.

## 2. Baselines

All baselines use the same nominal controller, the same saturation, the same seeds, and the same observations. They differ only in the update rule.

| Id | Baseline | Update | What it represents |
| --- | --- | --- | --- |
| B0 | Fixed nominal | None | The cost of doing nothing |
| B1 | Robust lumped compensator | Disturbance observer, \(\hat\theta\) frozen for the whole trial | ADRC / DOBC [han2009adrc, chen2016dobc] |
| B2 | Disturbance observer with the method's gate turned off | Same observer as the fallback, always on | Separates "always lump" from "lump only when ambiguous" |
| B3 | Online system identification | Recursive least squares on \((\alpha/m,\ \alpha/I)\) only, no bias or delay column | Composite / sysID [slotine1989composite, glushchenko2024composite] in reduced form |
| B4 | Generic residual adaptation | One linear residual in \((y, u)\), plus a small MLP residual (one hidden layer, 32 units) trained by SGD on the process residual, reported as two rows | Lumped learned dynamics [jiahao2023online, mei2025meta] |
| B5 | Architectural selective residual | Adapt only an additive wrench residual; never adapt ratios or bias | The fixed split in [yadav2026selective], reduced to this plant |
| B6 | Oracle attribution | The plant's cause label selects the matched write. The label is read inside the evaluation harness from the ground-truth record. No other method receives it | Upper reference, not a competitor |

B4's MLP is the only trained network. It is small, it is a baseline, and it is not started in Phase 00. Its training budget is capped at 2 minutes of wall time per trial on the local GPU or CPU, using only that trial's past window. It does not see future samples or cause labels.

B3 is intentionally unable to represent bias. The expected failure is a mass-ratio write under a pure measurement bias. That failure is a result if it appears, and it is the reason B3 is in the table.

## 3. Leakage barrier

The plant wrapper returns \(y_k\) and accepts \(u_k\). Ground truth \((x, d, b, \alpha, \delta, m, I)\) is written to an evaluation record by the wrapper. The controller process imports a module that does not contain the evaluation record's reader. Tests in Phase 1 should import the controller and fail if that reader is reachable.

Oracle B6 is implemented in the evaluation harness, not in `src/delta`. The harness may read the evaluation record. The harness may not pass the label into B0–B5 or into the proposed method.

Calibration seeds and test seeds are disjoint ranges. Held-out disturbance waveforms are named in Section 4 before they are generated. Thresholds \(\lambda\), \(\gamma\), \(\sigma_{\min}\), PD gains, and observer bandwidth are computed from calibration seeds and then treated as constants.

Shared randomness: the plant noise generator and the probe generator use different streams. The probe stream is not reseeded from the noise stream.

## 4. Conditions

Disturbances are injected in the plant, one implementation path each, so a "mass change" is not secretly implemented as a wrench.

### 4.1 Isolated, analytical twin

For each cause, 30 test seeds, calibration separate:

| Code | Injection | Writable target if the class is a singleton |
| --- | --- | --- |
| C0 | None | H0 or H1 under sensor noise |
| C1 | White sensor noise, standard deviation set in config | H1, no write |
| C2 | Constant bias on position and pitch | H2 |
| C3 | Sensor delay of 3 samples | H3 |
| C4 | Actuation delay of 3 samples | H4 |
| C5 | Motor lag \(\tau_m = 0.08\,\mathrm{s}\) | H4, and ambiguous versus C4 is acceptable at low frequency |
| C6 | Constant vertical wrench | H5 |
| C7 | Shared effectiveness \(\alpha = 0.7\) | H6/H7 ratios, not a separate mass |
| C8 | Mass scaled by 1.4, \(\alpha = 1\) | Same ratios as a story about mass, distinct from C7 only if \(I\) did not scale and torque is excited |
| C9 | Asymmetric \(\alpha_1 = 0.6\), \(\alpha_2 = 1\) | H8 |
| C10 | Colored sensor noise, first-order filter | H1 or ambiguous or H9. A ratio write is a false adaptation |

C7 versus C8 is supposed to be confusable on the force channel and separable when differential thrust is excited. Both the passive policy and the probe policy are run. The probe policy is a separate factor, not a replacement of the passive run.

### 4.2 Pairs that should be ambiguous without a probe

Run the passive controller and the probe-enabled controller:

- C2 versus C6 at hover, small thrust variation;
- C4 versus C5 with a smooth reference;
- C7 versus C6 with thrust held near hover;
- C7 versus C8 with torque excitation withheld by a reference that does not demand pitch rate.

Expected pattern, to be confirmed rather than tuned: passive attribution is ambiguous or wrong; the probe reduces the error on the pairs whose intervention exists in the identifiability table; the probe does not separate \(\alpha\) from \(m\) on the force channel, because that separation does not exist.

### 4.3 Cause switches

Stage A for 10 s, stage B for 10 s, reference a figure-eight or a waypoint circuit that is fixed in the config.

| Switch | Stage A | Stage B | Wrong write that should be punished |
| --- | --- | --- | --- |
| S1 | C6 constant wrench | C0 | A ratio written during A and kept during B |
| S2 | C8 mass change | C0 | A wrench state that is acceptable, versus a ratio that is also acceptable; the lumped observer should recover |
| S3 | C2 bias | C6 wrench | A mass-ratio write during A |
| S4 | C7 gain loss | C9 asymmetric loss | A symmetric-ratio write held into B |
| S5 | C4 delay | C10 colored noise | A delay compensation held into B |

S1 is the primary endpoint.

### 4.4 Combined and held-out

- Combos, test only: C2+C6, C7+C6, C4+C8. The correct output may be ambiguous. Abstention with fallback is a success. A confident single label is not required.
- Held-out waveforms, not used to set \(\gamma\): a gust with a raised-cosine profile, a slow \(\alpha\) ramp from 1 to 0.75, a bias random walk, and a delay of 4 samples (the library contains 1, 2, 3, and 5, so 4 is in range but the training of thresholds did not use delay 4 if calibration uses delay 3 only). Calibration uses C0–C10 at the nominal magnitudes. Test magnitudes include 50% and 150% of the nominal injection, and those scales are not used for calibration.

### 4.5 MuJoCo replication

Repeat C0, C6, C7, S1, and S3 with MuJoCo as the plant and the analytical predictor unchanged. Do not retune gains or \(\gamma\). A drop relative to the analytical twin is reported as transfer across integrators, not hidden by retuning. If MuJoCo cannot represent a pure sensor bias, the bias is added in the wrapper after the physics step. The wrapper is the only place that addition is allowed, and it remains on the plant side of the leakage barrier.

## 5. Metrics

Report mean and 95% bootstrap interval over seeds. Do not report a single best seed.

| Metric | Definition | Primary? |
| --- | --- | --- |
| Class-set accuracy | 1 if the declared class equals the planted class or, for a known non-identifiable pair, the declared class is the correct equivalence set or ambiguous. A confident wrong singleton scores 0. | Yes, on isolated conditions |
| False structured write rate | Fraction of windows that write a ratio, delay, or bias that is not in the planted class | Yes |
| Abstention coverage | Fraction of windows declared ambiguous or H9 | Reported with accuracy, so a constant abstention cannot win silently |
| Tracking RMSE | Position RMSE and absolute pitch error, split into stage A and stage B | Yes on switches |
| Post-switch excess cost | Stage-B position RMSE minus B6's stage-B RMSE | Primary scientific endpoint on S1 |
| Recovery time | Time from the switch until position error stays below \(0.05\,\mathrm{m}\) and pitch error stays below \(3^\circ\) for \(2\,\mathrm{s}\). If it never happens, the trial is censored at the horizon and counted as not recovered | Yes |
| Divergence | \(|\varphi| > 45^\circ\) or position error \(> 2\,\mathrm{m}\) | Safety constraint |
| Control effort | Mean squared command and time spent in saturation | Secondary |
| Adaptation cost | Number of structured writes, \(\|\Delta\hat\theta\|\), probe energy \(\sum \|u^{\mathrm{probe}}\|^2 h\), and false structured writes | Yes |
| Generalization gap | The same tracking and false-write metrics on the 150% and held-out waveform sets minus the nominal-magnitude set | Yes |

B6 is excluded from every ranking that claims a method won. It is drawn as a reference line.

## 6. Success and stop rules

These rules decide whether Phase 1 continues toward a paper. They are evaluations of future outputs. They are not predictions, and they are not results.

Continue only if all of the following hold on the analytical twin, with frozen thresholds, on the test seeds:

1. On C7 with torque excitation, class-set accuracy exceeds B4 and exceeds B0's implicit "always nominal" label by a margin fixed as 0.2 absolute accuracy. The number 0.2 is a planning gate, not a p-value.
2. On the passive C2-versus-C6 hover comparison, the method's false mass-ratio write rate is lower than B3's.
3. On S1, the method's stage-B position RMSE is lower than B4's and lower than B5's, and its divergence rate is no higher than B1's.
4. On C10, the false structured write rate stays below the C7 rate. Colored noise must not look like a mass change more often than a real ratio change does.
5. The MuJoCo S1 replication preserves the sign of the stage-B gap versus B4. The magnitude may shrink.

Stop, and do not write a positive paper, if item 3 fails. A negative result — lumped compensation dominates selective writes on this plant — may be reported only if items 1 and 2 succeeded, because otherwise the attributor itself did not function and the comparison is uninformative. If item 1 fails, the library or the excitation is wrong; fix the analysis or stop. Do not add a neural attributor to rescue item 1.

## 7. Compute

Analytical trials are CPU-scale. Thirty seeds times the isolated conditions times two probe settings is on the order of a few thousand short rollouts of 20 s at 100 Hz. That is a laptop workload. The MLP baseline is the only GPU candidate and is capped per trial. No foundation model, no Isaac parallel training, and no multi-day run is part of this protocol.

## 8. What Phase 1 must not change after seeing test seeds

- The hypothesis library's columns.
- Gains, \(\lambda\), \(\gamma\), \(\sigma_{\min}\), observer bandwidth, probe frequencies.
- The definition of S1 as the primary endpoint.
- The leakage barrier.
- The success gates in Section 6.

A change is an amendment dated before the new test seeds, and the old seeds are not reused as confirmation.
