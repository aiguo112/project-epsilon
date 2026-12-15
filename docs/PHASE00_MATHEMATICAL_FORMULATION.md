# Phase 00 — Mathematical Formulation

Project Delta. Audit date: 2026-12-15.

This note fixes the plant, the observation model, the residual, and the adaptation action that later documents use. It is a formulation, not a theorem paper and not an experimental result. Proof obligations are marked as such and are scheduled in [PHASE00_IDENTIFIABILITY_ANALYSIS.md](PHASE00_IDENTIFIABILITY_ANALYSIS.md).

## 1. Plant

Phase 1 studies a planar quadrotor because it is underactuated, has a known Newton–Euler structure, and can host matched and unmatched effects without a perception network. The continuous state is

\[
x = \begin{bmatrix} p_x & p_z & \varphi & v_x & v_z & \omega \end{bmatrix}^{\top}.
\]

Collective thrust and torque are \(T = T_1 + T_2\) and \(\tau = \ell(T_1 - T_2)\). With mass \(m\), inertia \(I\), and gravitational acceleration \(g\),

\begin{align}
\dot p_x &= v_x, &
\dot p_z &= v_z, &
\dot\varphi &= \omega, \\
\dot v_x &= -\frac{T}{m}\sin\varphi + \frac{d_x}{m}, \\
\dot v_z &= \frac{T}{m}\cos\varphi - g + \frac{d_z}{m}, \\
\dot\omega &= \frac{\tau}{I} + \frac{d_\tau}{I}.
\end{align}

The wrench \((d_x, d_z, d_\tau)\) is an external disturbance. It is not assumed constant. The nominal model used by the controller replaces \((m, I, T, \tau, d)\) with \((\hat m, \hat I, \hat T, \hat\tau, 0)\).

A scalar linear system is used only to expose rank loss cleanly:

\[
x_{k+1} = a x_k + b u_k + d_k, \qquad y_k = x_k + c + \nu_k.
\]

Claims that hold only for this scalar system are labeled as such.

## 2. Commands, actuators, and delay

The controller emits a command \(u_k = (u_{1,k}, u_{2,k})\). Motor \(i\) applies

\[
T_{i,k}^{\mathrm{app}} = \alpha_i \, k \, \mathrm{sat}(u_{i, k - \delta_a}),
\]

with effectiveness \(\alpha_i \in (0, 1]\), nominal gain \(k > 0\), saturation, and integer actuation delay \(\delta_a \geq 0\). A first-order lag can replace the pure delay:

\[
T_{i,k+1}^{\mathrm{app}} = \left(1 - \frac{h}{\tau_m}\right) T_{i,k}^{\mathrm{app}} + \frac{h}{\tau_m}\alpha_i k \, \mathrm{sat}(u_{i,k}),
\]

with sample time \(h\) and lag \(\tau_m\). Pure delay and lag are different hypotheses. A short window can make them hard to separate; that pair is an explicit equivalence test in the protocol.

Degradation means \(\alpha_i < 1\) or a nonzero actuator bias added inside the saturation. A shared loss \(\alpha_1 = \alpha_2 = \alpha\) scales both force and torque. An asymmetric loss changes the mix of force and torque.

## 3. Observation

The method never receives \(x\). It receives

\[
y_k = x_{k - \delta_s} + b + \nu_k.
\]

Here \(\delta_s\) is sensor delay, \(b\) is a bias, and \(\nu_k\) is sensor noise. In Phase 1, \(b\) and \(\delta_s\) are the perception surrogate: they are what a vision estimator would contribute if it were slow or biased. A camera network is not part of the plant yet. A later phase may replace \(b\) by a state- and scene-dependent map. That replacement is a new identifiability problem, not a small implementation detail.

Two residuals are defined so that a single fused state cannot hide the source.

**Measurement residual**, before any correction of the predictor state \(\bar x\):

\[
\rho_k = y_k - \bar x_{k|k-1}.
\]

**Process residual**, from the nominal discrete map \(f_{\hat\theta}\):

\[
\Delta_{k+1} = \bar x_{k+1|k}^{\mathrm{free}} - f_{\hat\theta}(\bar x_{k|k}, u_k).
\]

\(\bar x^{\mathrm{free}}\) is the state obtained by integrating the nominal model open-loop from the last accepted state, or by a finite difference of a proprioceptive channel when that channel exists. The original project statement defined one residual, \(\Delta(t) = \mathrm{observed}(t+1) - \mathrm{predicted}(t+1)\). That object is \(\rho\) after a one-step shift if the predictor is fed the raw observation. Section 5 shows why that single object is not a cause label.

If a second channel exists, write \(y^{(1)}\) and \(y^{(2)}\). Their difference is allowed as an observation. Phase 1 has one channel. Phase 2 may add a specific-force model of an accelerometer that does not pass through the same bias as the position channel.

## 4. Nominal predictor and discrete residual

Let \(\hat\theta = (\hat m, \hat I, \hat\alpha_1, \hat\alpha_2, \hat\delta_a, \hat\delta_s, \hat b)\). The nominal one-step map \(f_{\hat\theta}\) is the sampled version of Section 1 with \(\hat d = 0\), \(\hat\alpha_i = 1\), and zero delays and bias. Sampling is fixed before any experiment, either explicit Euler or RK4, and the analytical twin uses the same scheme as the predictor. MuJoCo is allowed to use its own integrator. That difference is an unmodeled-dynamics condition, and the log must name it as such.

The innovation the project originally wrote is

\[
r_{k+1} = y_{k+1} - f_{\hat\theta}(y_k, u_k).
\]

The implemented method is required to log \((\rho_k, \Delta_k, r_k)\) separately. Attribution may use all three. A result that uses only \(r_k\) must be reported as the single-residual ablation.

## 5. Scalar calculation that fixes the architecture

Assume \(\nu = 0\) and constant \(d, c\). The predictor is \(\hat y_{k+1} = a y_k + b u_k\). Then

\begin{align}
y_{k+1} &= a x_k + b u_k + d + c, \\
r_{k+1} &= d + (1 - a)c.
\end{align}

The map \((d, c) \mapsto r\) has a one-dimensional kernel. For any scalar \(s\),

\[
(d, c) \quad\text{and}\quad \bigl(d + (a - 1)s,\; c + s\bigr)
\]

produce the same residual. A constant disturbance and a constant sensor bias are not separated by \(r\) on a linear system whose predictor is driven by the biased measurement.

If the predictor is instead rolled forward from a state that is not reset to \(y_k\), the process residual tracks \(d\) and the measurement residual tracks \(c\). Separation is a property of the information split, not of the residual magnitude.

Adding an unknown input gain \(b_{\mathrm{true}} = \beta b\) gives

\[
r_{k+1} = (\beta - 1) b\, u_k + d + (1 - a)c.
\]

Variation in \(u\) separates the coefficient of \(u_k\) from the constant term. The constant term still mixes \(d\) and \(c\). Magnitude of \(r\) does not select among these explanations. A regression with an explicit column for \(u_k\) and a column of ones does.

## 6. Vertical channel of the planar quadrotor

Around small pitch, with commanded collective thrust \(T^{\mathrm{cmd}}_k = k(u_{1,k} + u_{2,k})\) and shared effectiveness \(\alpha\),

\[
\dot v_z = \frac{\alpha}{m} T^{\mathrm{cmd}} - g + \frac{d_z}{m}.
\]

A regression of vertical acceleration on \(T^{\mathrm{cmd}}\) has slope \(\alpha/m\) and intercept \(-g + d_z/m\), plus whatever a biased velocity or position sensor leaks into the acceleration estimate. The identifiable objects on this channel alone are the slope and the intercept.

Consequences, used as constraints on the method:

- \(\alpha\) and \(m\) do not have separate columns. Writing a physical mass, or a physical motor gain, from this channel alone overclaims the data.
- An additive vertical wrench moves the intercept. A thrust sweep moves the slope. A single hover equilibrium moves neither relative to the other, so hover data do not separate them.
- Known \(g\) predicts the healthy intercept. An intercept that disagrees with \(-g\) supports an additive acceleration bias. It still does not say whether that bias is a force or a sensor, unless the measurement residual and the process residual are separated as in Section 3.
- An accelerometer measures specific force. It does not measure \(\dot v_z\) directly. Phase 1 must declare which quantity is synthetic "acceleration." Mixing the two makes the gravity term look like a bias.

The torque channel has the same scale ambiguity: a regression on differential thrust identifies \(\alpha / I\) if the same \(\alpha\) multiplies both motors. The pair of slopes identifies the ratio \(I/m\) and the product structure \(\alpha/m\), \(\alpha/I\). A payload at the center of mass and a uniform loss of motor gain move \(I/m\) differently. That comparison is a permitted hypothesis. It is not available from the force channel alone.

## 7. Hypothesis library

Phase 1 tests structured explanations. Each explanation is a restricted parameter change. The library is the scientific object. A network is not a substitute for it.

| Id | Name | Free object | What is held fixed |
| --- | --- | --- | --- |
| H0 | Nominal | none | all of \(\hat\theta\), \(d = 0\) |
| H1 | Sensor noise | covariance of \(\nu\) only | parameters and bias |
| H2 | Measurement bias | \(b\) | process parameters, \(d = 0\) |
| H3 | Sensor delay | \(\delta_s\) in a small integer set | process parameters |
| H4 | Actuation delay or lag | \(\delta_a\) or \(\tau_m\) | mass, inertia, bias |
| H5 | Additive wrench | \((d_x, d_z, d_\tau)\) over a short window | \(\alpha, m, I, b\) |
| H6 | Thrust-to-mass ratio | slope \(\alpha/m\) | separate \(m\) and \(\alpha\) are not written |
| H7 | Inertia-to-gain ratio | slope \(\alpha/I\), compared with H6 | separate \(I\) is not written from one channel |
| H8 | Asymmetric actuator loss | \(\alpha_1 \neq \alpha_2\) | external torque held at 0 |
| H9 | Unmodeled memory | a residual that depends on a lagged state outside \(x\) | the best static member of H0–H8 |

H1 is the explanation that forbids adaptation. H9 is the explanation that a static physics library has failed. H9 may later contain a small residual model. In Phase 1 that model is a linear function of a predeclared history, so the comparison stays a nested regression. A neural residual is a baseline, defined in the protocol, and is not the attribution rule.

The decision is not \(\arg\min \|r\|\). Fit each hypothesis by least squares on a window that the controller has already committed to. Let \(L_j\) be the windowed squared residual and \(p_j\) the number of free parameters. Rank hypotheses by a predeclared score, initially

\[
J_j = L_j + \lambda p_j,
\]

with \(\lambda\) chosen on the calibration seeds only. Let \(j^\star\) and \(j^{\circ}\) be the best and second best. Declare **ambiguous** when

\[
J_{j^{\circ}} - J_{j^\star} < \gamma
\]

or when the regressor for \(j^\star\) is ill-conditioned. \(\gamma\) and the condition threshold are calibration parameters. They are not retuned on test seeds.

Ambiguous includes the pairs that Section 5 and Section 6 say are confusable: constant wrench versus measurement bias on a single fused residual; mass versus shared motor gain on one channel; short delay versus lag.

## 8. Selective adaptation and fallback

Let \(z_k\) be the controller state. The nominal control law is a cascaded position and attitude law \(u_k = \pi(z_k, x^{\mathrm{ref}}_k; \hat\theta_k)\), specified numerically in the protocol. Adaptation writes into \(\hat\theta\) only.

- If the winning hypothesis is H0 or H1, do not write \(\hat\theta\).
- If the winner is a singleton process hypothesis (H5–H8) and the excitation score on its regressor exceeds the calibration threshold, write only that hypothesis's free object. Decay the write when the hypothesis stops winning, with a time constant matched to that hypothesis.
- If the winner is H2 or H3, write the measurement correction. Do not write \(m\), \(I\), or \(\alpha\).
- If the winner is H4, write the delay or lag compensation. Do not write a wrench.
- If the decision is ambiguous or H9, freeze \(\hat\theta\) and enable a lumped disturbance compensator whose state is not copied back into \(\hat\theta\).

The lumped compensator is the safe action under non-identifiability. It is also a baseline. The method's claim is the rule that chooses between a structured write and this compensator.

A probe is an additive dither on collective thrust and on differential thrust. It is allowed only inside a predeclared envelope: pitch, altitude error, and command margins. Outside that envelope the probe is withheld and the decision stays ambiguous if the passive data do not separate the class. Probing is an intervention. It is part of the method, and its energy is an adaptation cost, not a hidden input.

## 9. Closed loop

Under \(u_k = \pi(y_k)\), the command is correlated with sensor noise and with disturbances. A regression of \(r_{k+1}\) on columns that contain \(u_k\) is then a closed-loop identification problem [ljung1999system]. Phase 1 handles this in three concrete ways, not by assuming open-loop data:

1. The probe, when permitted, is generated by a random generator independent of \(\nu_k\).
2. Calibration reports the smallest singular value of each hypothesis regressor. A write is forbidden below the threshold even if \(J_j\) wins.
3. The instrumental-variable composite law of Glushchenko and Lastochkin [glushchenko2024composite] is a baseline, not the proposed attributor. It targets parameter convergence under an external torque. It does not test H2 or H4.

## 10. What this formulation refuses

- Residual magnitude is not a cause.
- A single fused state is not a sufficient statistic for the seven-way question.
- Mass, inertia, and motor effectiveness are not three independent knobs on one rigid-body trajectory.
- A universal residual approximator can reduce \(L_j\) while destroying the attribution, because it can represent several rows of the library at once. That is why the attributor stays a nested comparison even if a later residual model is nonlinear.
- Ground-truth \((d, b, \alpha, \delta, m)\) may be logged by the simulator. They are not arguments of \(\pi\), of \(J_j\), or of the probe rule.

## 11. Objects Phase 1 must implement, and nothing else

1. Analytical planar quadrotor with the injections in Sections 2 and 3.
2. Separate logs of \(\rho\), \(\Delta\), and \(r\).
3. The hypothesis library and the ambiguous rule.
4. The write rule and the lumped fallback.
5. The same controller with each baseline's update rule swapped in.

No vision backbone, no foundation model, and no large residual network are required to test this formulation. A neural residual enters only as the generic-adaptation baseline defined in the protocol.
