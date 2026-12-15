# Phase 00 — Identifiability Analysis

Project Delta. Audit date: 2026-12-15.

The question is which physical causes can be distinguished from the residuals defined in [PHASE00_MATHEMATICAL_FORMULATION.md](PHASE00_MATHEMATICAL_FORMULATION.md), under which extra observations or interventions, and which causes remain confusable. This note does not report a simulation result. Statements with a complete linear-algebra argument are marked **derived**. Statements that still need a formal proof on the nonlinear quadrotor are marked **obligation**.

## 1. Decision, stated first

One-step residual magnitude does not identify the cause. On the information available to a controller that sees only a fused state, several of the seven sources lie in the same equivalence class. Identification becomes a statement about classes, regressor rank, and interventions. Selective adaptation is justified only when the class is a singleton and the corresponding regressor is excited. Otherwise the supported action is to reject a lumped disturbance and to leave the structured parameters unchanged.

This is a feasibility result. It is also the reason the original wording of the project is not, by itself, a paper.

## 2. Sources and the signatures that are actually different

| Source | Structured signature on an excited window | Collapses into |
| --- | --- | --- |
| Sensor noise, white, zero mean | No parameter column reduces the held-out residual below the noise floor. The residual stays unpredictable from \((y, u)\). | A too-rich library, which fits the noise in-sample |
| Measurement bias | Constant column in the measurement residual \(\rho\), and the kernel computed in Section 3 once \(\rho\) is fused into the predictor state | Constant wrench, actuator bias |
| Sensor delay | Residual aligned with a shift of \(y\), approximately a velocity term on smooth signals | Unmodeled first-order filtering of the measurement |
| Actuation delay or motor lag | Residual aligned with \(u_k - u_{k-\delta}\) or with a lagged thrust state | Input-gain error on a nearly constant command |
| External wrench | Additive column. Independent of thrust magnitude once the nominal acceleration is subtracted | Actuator bias; measurement bias if only the fused residual \(r\) is kept |
| Parametric error in \(m\) or \(I\) | Slope of acceleration versus thrust, or of angular acceleration versus torque | Shared motor effectiveness. See Section 4 |
| Actuator degradation | Multiplicative column in \(u\). Asymmetry across motors changes the force/torque mix | Mass or inertia change that preserves the same ratios |
| Unmodeled dynamics | Held-out residual remains predictable from lagged variables outside the nominal state after the best static hypothesis is removed | Colored noise; a state-dependent perception bias on a single channel |

The right-hand column is the scientific content. A method that reports only a class label, with no "ambiguous" output, will be wrong on those pairs even if its tracking error is small.

## 3. Derived: bias and disturbance share a kernel

Plant: \(x_{k+1} = a x_k + b u_k + d\), observation \(y_k = x_k + c\), predictor \(\hat y_{k+1} = a y_k + b u_k\), constants \(d\) and \(c\), no noise.

\[
r_{k+1} = d + (1-a)c.
\]

**Derived.** The equivalence class of explanations is the line

\[
d + (a-1)s, \qquad c + s, \qquad s \in \mathbb{R}.
\]

No function of the scalar sequence \(r\) selects a unique pair \((d, c)\).

**Derived.** If the process is rolled forward without resetting the predictor state to \(y_k\), and the measurement residual \(\rho_k = y_k - \bar x_k\) is retained, then a constant \(c\) is visible in \(\rho\) and a constant \(d\) is visible in the process mismatch. The split is lost again if a filter copies \(\rho\) into \(\bar x\) with a gain that the attributor treats as truth. Phase 1 therefore logs \(\rho\) before the correction and forbids a parameter write that uses only the corrected state.

**Obligation.** Extend the kernel calculation to the planar quadrotor linearization along a hover and along a thrust sweep, with vector bias \(b \in \mathbb{R}^6\) and wrench \(d \in \mathbb{R}^3\). The expected conclusion is a computable nullspace, not a new narrative: any component of \(b\) that enters the next prediction through the same channels as \(d\) remains confusable until a second sensor or a known input excitation breaks the column dependence.

## 4. Derived: mass and collective effectiveness are one slope

On the vertical channel at small pitch,

\[
\dot v_z = \frac{\alpha}{m} T^{\mathrm{cmd}} - g + \frac{d_z}{m}.
\]

**Derived, inside this model.** Least squares of an acceleration estimate on \(T^{\mathrm{cmd}}\) recovers the slope \(\alpha/m\) and an intercept. It does not recover \(\alpha\) and \(m\) as separate numbers. A hover point is one equation in those unknowns plus \(d_z\). A thrust sweep adds the slope and still leaves \(\alpha\) and \(m\) tied together.

**Obligation.** Repeat the rank count on the coupled \((v_x, v_z, \omega)\) linearization with shared \(\alpha\) and with \(\alpha_1 \neq \alpha_2\). The Phase-00 expectation, to be proved before any attribution accuracy is quoted, is:

- Shared \(\alpha\), unknown \(m\), unknown \(I\), known \(g\): the data determine \(\alpha/m\) and \(\alpha/I\), hence \(I/m\), and not the triple \((\alpha, m, I)\).
- A center-of-mass payload changes \(m\) and \(I\) in a declared ratio. A uniform motor loss scales \(\alpha\) and leaves \(I/m\) fixed. Those two stories are different points in \((\alpha/m, \alpha/I)\) and are separable when both the force channel and the torque channel are excited.
- They are not separable from hover data, and they are not separable from a force channel alone.

The adaptation rule writes the ratios. It does not write a standalone mass unless an independent scale is measured. That restriction is a contribution relative to a generic "adapt the physical parameters" story, and it is a limitation the paper must state.

Gravity does not remove the ambiguity. It fixes the healthy intercept. An accelerometer-style specific-force measurement removes \(g\) from the observation and changes the intercept argument. The sensor model has to be chosen explicitly before the intercept is interpreted.

## 5. Derived: multiplicative and additive inputs separate when the command varies

Replace \(b u_k\) by \(\beta b u_k\) in the scalar plant of Section 3 and keep the fused predictor. Then

\[
r_{k+1} = (\beta - 1)\, b u_k + d + (1-a)c.
\]

**Derived.** If \(u_k\) takes at least two values, the column of \(u_k\) is linearly independent of the constant column, so \(\beta\) is separated from the lumped constant \(d + (1-a)c\). If \(u_k\) is held near one value, \(\beta\), \(d\), and \(c\) collapse to a single offset.

**Obligation.** Show the same split for collective thrust on the quadrotor, and show that it fails inside a deadband where the thrust command barely moves. The protocol's passive closed-loop condition is expected to fail this split. The collective-thrust dither is the intervention that restores it, provided the dither is independent of the sensor noise [ljung1999system].

## 6. Delay, lag, and unmodeled memory

**Obligation.** For a command that is persistently exciting of sufficient order, compare three nested regressions of the process residual:

1. columns in the instantaneous \(u_k\) (gain and bias);
2. columns in \(u_k\) and \(u_{k-\delta}\) for \(\delta\) in a predeclared set (pure delay);
3. columns in a one-step lag state (first-order motor pole).

The claim to prove is local, not universal. On a short, smooth command, the three regressors are nearly collinear, so the decision must be ambiguous. On a chirp whose frequency approaches the Nyquist frequency of the sample time, a pure delay and a lag predict different magnitude profiles: the delay keeps the input amplitude and changes the phase; the lag attenuates. The experiment should use that chirp as a probe, inside the pitch envelope, and should also include a negative control at low frequency where abstention is the correct output.

Unmodeled memory is the remainder after the best static member of the library. **Obligation:** on a held-out window, test whether lagged residuals still predict the next residual. If they do, return H9. If a nonlinear function class is substituted for the lagged linear test, the test can report H9 because it fit noise. Phase 1 keeps the linear lagged test. Colored noise is a required negative control: it should increase H9 or ambiguous decisions, and it should not produce a mass or gain write.

A perception map that depends on velocity can imitate H9 when only one channel exists. **Derived from the single-channel construction:** no residual functional separates "unmodeled dynamics" from "state-dependent bias in the only sensor" without an assumption that one of them is absent. The honest output is ambiguous between H2-extended and H9. A second channel that does not share the bias is the intervention that splits them. That channel is out of scope for the first experiment and is the natural Phase 2 use of a vision estimator.

## 7. Active interventions that the passive residual does not replace

| Ambiguity | Passive residual | Intervention that can split it |
| --- | --- | --- |
| Constant wrench vs measurement bias | Same fused residual | Keep \(\rho\) and the process residual separate; or add a second sensor |
| Mass vs shared motor gain | Same slope \(\alpha/m\) | Do not split them. Report the ratio. Use force and torque together only to test \(I/m\) |
| Payload at the center of mass vs uniform \(\alpha\) loss | Confounded on one channel | Excite differential thrust and compare \(I/m\) |
| Actuator gain vs additive wrench | Confounded at constant thrust | Thrust-magnitude sweep or independent dither |
| Delay vs lag | Confounded on smooth commands | High-frequency dither inside the safety envelope; abstain if the envelope forbids it |
| White noise vs any structured cause | Structured fit does not help on held-out data | No probe. Do not adapt |
| Unmodeled dynamics vs state-dependent perception bias | Same single-channel remainder | A second sensing modality |

Interventions are not free. The probe energy counts in the adaptation cost, and a probe that would leave the pitch or altitude envelope is refused. Refusal leaves the controller on the lumped compensator. That refusal is part of the hypothesis, because an attributor that probes unsafely can reduce attribution error while increasing tracking error and divergence.

This table is the project's version of active diagnosis. Classical fault isolation already uses auxiliary signals to separate faults that passive outputs mix. The obligation here is the table for this plant, not a claim that active diagnosis is new. Gao, Cecati, and Ding locate active fault diagnosis as its own family beside passive model-based isolation [gao2015survey].

## 8. Closed-loop confounding

Under feedback, \(u_k\) depends on past noise and past disturbances. A least-squares fit of a process residual on \(u_k\) can then credit the controller for a disturbance, or credit a disturbance for a parameter [ljung1999system].

**Obligation.** Give a sufficient excitation condition for each writable hypothesis: the smallest singular value of its regressor, evaluated on the probe-augmented command, must dominate the correlation induced by \(\pi\). The Phase-00 design response, already fixed so the experiment cannot quietly change it, is:

- no structured write when that singular value is below the calibration threshold;
- probe noise independent of \(\nu_k\);
- a baseline that is the instrumental-variable composite update [glushchenko2024composite], which is designed for parameter convergence under an external torque and is not expected to answer the measurement-bias rows.

If the singular-value gate is removed, attribution accuracy on closed-loop noise is not interpretable.

## 9. Why lumped adaptation can win the wrong contest

Disturbance-observer and ADRC designs estimate a total effect and cancel it [han2009adrc, chen2016dobc]. Online residual models do the same with a learned function [jiahao2023online, mei2025meta, zhou2025legged, yadav2026selective]. While the cause is constant, cancellation can produce a small tracking error without naming the cause.

The tracking error stops being a proxy for attribution when the cause changes or the operating point changes.

- A mass ratio written to explain a transient wind remains after the wind stops and then acts as a persistent model error.
- A wrench state that explains a true payload is forgotten on the observer's time constant and the payload error returns.
- A measurement bias absorbed into \(\hat m\) rotates into a different inertial residual when the vehicle pitches, because the bias was in the sensor frame and the mass write is in the model.

**Obligation.** Formalize at least one of these as an inequality on a two-stage trajectory: stage A with cause \(c_A\), stage B with cause \(c_B\), same feedback law, same excitation. Compare post-switch quadratic tracking cost of (i) the matched structured write, (ii) a lumped residual write that was optimal on stage A, and (iii) no write plus a lumped compensator that is not stored into \(\hat\theta\). The paper's empirical claim is the same comparison, pre-registered in the protocol, not a general dominance theorem over all controllers.

If the inequality does not hold on the analytical twin, the motivation for selective writes is unsupported on this plant. That outcome is a stopping rule in [PHASE00_RESEARCH_DECISION.md](PHASE00_RESEARCH_DECISION.md).

## 10. Relation to causal language

The intervention table is causal in the limited sense that a dither changes the command independently of the sensor noise and the regressor rank changes with it [scholkopf2021causal]. Phase 1 does not need a learned causal representation, a latent confounder model, or a neural causal discovery algorithm. Those tools become relevant if Phase 2 replaces \(b\) by a high-dimensional visual estimator whose bias depends on scene variables that are not in \(x\). Using them in Phase 1 would hide the rank failures that this note already exhibits with linear regression.

## 11. Proof obligations before any accuracy number is published

1. Nullspace of fused bias versus wrench on the quadrotor linearization.
2. Identifiable coordinates \((\alpha/m, \alpha/I)\) and the non-identifiability of \((\alpha, m, I)\).
3. Rank condition that separates multiplicative gain from additive wrench, and the hover counterexample where it fails.
4. Frequency condition that separates delay from lag, and the low-frequency case where abstention is required.
5. One post-switch cost comparison showing that a wrong structured write can exceed both the matched write and the frozen-parameter compensator.

Items 1–4 can be completed on the analytical model with symbolic or numerical rank checks. They do not require MuJoCo, a GPU, or a neural network. They are the first Phase 1 tasks.
