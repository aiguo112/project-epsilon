# Phase 00 — Novelty Matrix

Project Delta. Audit date: 2026-12-15.

Rows are methods with a verified record in [literature/references.bib](../literature/references.bib). "Delta, conditional" is the proposed Phase 1 method. It is not a result. Citations for each row live in [PHASE00_LITERATURE_AUDIT.md](PHASE00_LITERATURE_AUDIT.md).

Reading a cell: **Yes** means the checked paper does this on purpose. **Partial** means the paper does a restricted version. **No** means the checked design does not. **No** is not a quality judgment. ADRC's refusal to attribute is the feature Han specifies.

## 1. Capability matrix

| Method | Sees a residual or innovation | Isolates among specified causes | Represents perception bias, delay, wrench, parameter ratio, actuator loss, and unmodeled memory as alternative classes | Writes only a singleton class | Abstains into a lumped compensator when the class is not a singleton | Uses a probe when passive data are rank-deficient | Stability or regret statement in the checked paper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed nominal controller | No | No | No | No | No | No | Depends on the controller; none claimed here |
| ADRC / disturbance observer [han2009adrc, chen2016dobc] | Yes, as a total disturbance | No | No. Effects are lumped | No | The whole design is the lumped action | No | Surveyed with the observer designs |
| Parity and observer FDI [chow1984analytical, frank1990fault, gao2015survey] | Yes, structured residuals | Yes, inside a fault set | Partial. Actuator and component faults are standard; the seven-way observation model is not the object of these surveys | Partial, via reconfiguration after isolation [zhang2008reconfigurable] | Thresholds can withhold a fault decision | Active FDI is named as a separate family; the second Gao survey part was not opened | Detection properties, not a tracking regret |
| Adaptive actuator FDI [deluca2004adapt] | Yes | Yes, concurrent motor faults | No. The fault is an actuator torque. Parameters are a nuisance the detector must tolerate | Writes the fault decision, while adaptation continues | Thresholds | No | Experimental, on a planar arm |
| Composite adaptation [slotine1989composite] | Yes, tracking and prediction | No | No. Inertial parameters | Writes parameters under excitation | No | Needs persistent excitation | Lyapunov convergence |
| Multiple-model adaptive control [narendra1997multiple] | Yes, model errors | Yes, among the model bank | Only if an engineer puts those causes in the bank | Switches or tunes the selected model | Hysteresis can slow switching; not the same abstain rule | No | Stability for linear set-point control |
| IV-DREM composite rejection [glushchenko2024composite] | Yes | Partial. Torque disturbance versus parameters | No measurement-bias or delay class in the checked preprint | Writes parameters and rejects torque | No | Relaxed excitation, not a diagnostic probe | Global stability claim in the preprint |
| SINDy [brunton2016sindy] | Uses the vector field residual | Selects sparse terms | Only the terms placed in the library | Can return a sparse support | A dense library fit is the failure mode | Needs an informative dataset | No closed-loop robot stability |
| Neural-Fly [oconnell2022neuralfly] | Yes | No. Wind coefficients inside one basis | No. Aerodynamics are the modeled discrepancy | Writes the coefficient vector | No | Flight data, not a diagnostic probe | Exponential stability under the stated assumptions |
| RMA [kumar2021rma] | Implicit, through state-action history | No | No. One behavior latent | The latent is always an input to the policy | No | No | Experimental |
| Online KNODE-MPC [jiahao2023online] | Yes | No | No. One neural residual | The residual model is updated | No | No | Experimental, including a physical quadrotor |
| Meta residual MPC [mei2025meta] | Yes | No | No | Few-shot update of one residual | No | No | Simulation on oscillator, cart-pole, 2D quadrotor |
| RKHS residual MPC [zhou2025legged] | Yes | No | No. One residual stands in for model error and disturbance | Online least squares of that residual | No | No | Sublinear dynamic regret in the preprint |
| ASAP delta action [he2025asap] | Yes, sim versus real state | No | No. One delta action | The delta is trained, then the policy is fine-tuned | No | Real rollouts are the data, not a probe designed to split causes | Experimental |
| Selective EL residual [yadav2026selective] | Yes | No. The split is architectural | Partial. Inertia correction versus generalized force. No sensor, delay, or abstain class | Always adapts the force block; freezes the mechanical block | No | No | Experimental claim in the preprint, multiple platforms |
| Context dynamics [lee2020cadm] | Prediction loss | No | A latent context, not those classes | The latent is inferred continuously | No | No | Simulation |
| DreamerV3 [hafner2025dreamer] | Trains on prediction error | No | No | Updates one world model | No | No | Broad control benchmark |
| VLA / diffusion policies [black2025pi0, chi2023diffusion] | No plant residual | No | No | Fine-tuning updates the policy | No | No | Task success |
| **Delta, conditional** | Yes. \(\rho\), process residual, and fused \(r\) logged separately | Yes, as an equivalence class, including ambiguous | Yes, the H0–H9 library | Yes, and only the free object of that hypothesis | Yes. Freeze structured parameters and run a lumped compensator | Yes, inside a predeclared envelope | Not yet. Required before a control-theory venue |

## 2. What would make the conditional row false as a novelty claim

The row is a proposal. It stops being available if any of the following turns up in a record this audit did not open:

1. A planar or 3D quadrotor paper that already publishes the \((\alpha/m,\ \alpha/I)\) identification limit and the fused-residual kernel for bias versus wrench.
2. A multiple-model controller whose bank is this measurement-versus-process library and whose switching rule includes an explicit ambiguous state that freezes the inertial parameters.
3. A cause-switch experiment that already measures post-switch tracking after a wind explanation was written into a mass parameter.

Phase 1 starts with a targeted search for those three items. If one of them exists in archival form, the decision flips to NO-GO or to a replication study. The search terms are the equivalence pairs, not the phrase "physical intelligence."

## 3. Incremental-risk matrix

| Venue | Why the conditional claim can survive review | Why it can be rejected as incremental |
| --- | --- | --- |
| L4DC, CDC, ACC, then TCST or Automatica | Rank conditions and the post-switch inequality are control-theoretic | The kernel calculation may be judged a straightforward parity argument [chow1984analytical] |
| RSS or CoRL | The cause-switch experiment is a robotics result if the wrong write is clearly harmful and the MuJoCo cross-check agrees | Simulation-only attribution on a planar vehicle is thin next to Neural-Fly's wind-tunnel flights [oconnell2022neuralfly] and ASAP's humanoid results [he2025asap] |
| A computer-vision conference | Phase 2, if a visual bias is one of the classes and a second modality splits it | Phase 1 has no visual representation |

The appropriate first submission target is a learning-for-dynamics or control venue, after the five proof obligations in the identifiability note have been discharged. RSS or CoRL is a second target, and only with the cross-simulator cause-switch result in hand. A vision venue is not a Phase 1 target. The principal investigator's computer-vision background is reserved for the second sensing channel, which the identifiability note shows is necessary to split state-dependent perception bias from unmodeled dynamics.

## 4. Claim language that is unsupported

The following sentences are inconsistent with this matrix and should not appear in a proposal or a paper:

- "Residuals reveal the underlying cause of a physical discrepancy."
- "Selective adaptation for robots is introduced."
- "Existing methods cannot use prediction error."
- "A neural residual model attributes disturbances."

The supported sentence is:

**One-step residuals of a planar quadrotor determine an equivalence class among measurement, delay, wrench, inertial ratio, actuator effectiveness, and unmodeled memory. A structured parameter is updated only for a singleton class under a rank condition. Otherwise the nominal parameters stay frozen and a lumped compensator rejects the residual. The empirical claim is the tracking cost of violating that rule after the cause changes.**
