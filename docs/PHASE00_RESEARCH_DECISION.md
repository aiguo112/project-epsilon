# Phase 00 — Research Decision

Project Delta. Audit date: 2026-12-15.

> Note (2026-12-16): the CONDITIONAL GO below was the Phase 00 audit decision. It was later superseded by the registered S1 benchmark, whose decision is **NO-GO** (see [../results/registered/gates.json](../results/registered/gates.json)).

## Decision

**CONDITIONAL GO.**

The original hypothesis is not a 2027 paper in the form "temporal and structural properties of \(\Delta(t)\) identify which of seven physical causes is active, and the controller should adapt that component." One-step residuals of a fused state do not separate those causes. Verified methods already cancel lumped residuals, isolate faults inside a specified set, estimate inertial parameters under excitation, and adapt one preselected block of a residual model. A project that ignores those boundaries will reproduce an existing controller in simulation and will not have a result.

The project continues under a replacement claim, on a planar quadrotor, with classical hypothesis tests first. It stops if the pre-registered cause-switch comparison does not favor abstention over a wrong structured write.

## What was rejected

**Rejected as a novelty claim.** Discrepancy attribution, residual adaptation, and selective adaptation, as phrases, are occupied. The occupation is documented in [PHASE00_LITERATURE_AUDIT.md](PHASE00_LITERATURE_AUDIT.md) and [PHASE00_NOVELTY_MATRIX.md](PHASE00_NOVELTY_MATRIX.md). The closest public neighbor is a June 2026 preprint that freezes an Euler–Lagrange mechanical correction and adapts a generalized-force residual [yadav2026selective]. Neural-Fly already adapts a low-dimensional aerodynamic coefficient with a stability argument and physical wind experiments [oconnell2022neuralfly]. Fault diagnosis already treats isolation as a different task from detection [gao2015survey, chow1984analytical].

**Rejected as mathematics.** For the linear fused residual, constant disturbance and constant sensor bias lie on a line of indistinguishable explanations. On the quadrotor's vertical channel, shared motor effectiveness and mass appear only as the ratio \(\alpha/m\). These derivations are in [PHASE00_IDENTIFIABILITY_ANALYSIS.md](PHASE00_IDENTIFIABILITY_ANALYSIS.md). They are small, and they are enough to make the seven-way unique-cause story false.

**Rejected as an experiment.** MuJoCo manipulation, mobile navigation, CARLA, and Isaac Lab are the wrong first plants. Isaac Lab is installable in principle on this Windows machine and is unnecessary for a rank condition. The selected stack is the analytical planar quadrotor plus a MuJoCo cross-check [PHASE00_ENVIRONMENT_SELECTION.md](PHASE00_ENVIRONMENT_SELECTION.md).

**Rejected as a model class.** A neural network is not the attributor. The columns of the residual are known. A network is allowed only as the generic residual baseline, under the cap in the protocol.

## Replacement claim

One-step residuals determine an equivalence class among measurement bias, delay, noise, external wrench, thrust-to-inertia ratios, asymmetric actuator loss, and unmodeled memory. A structured parameter is updated only when the class is a singleton and its regressor is excited. Otherwise the structured parameters stay frozen and a lumped compensator rejects the residual. The result that would make this a paper is not a higher attribution score in isolation. It is a lower post-switch tracking cost than generic residual adaptation on the pre-registered switch from a constant wrench to no wrench, without a higher divergence rate than a robust compensator that never writes parameters.

That claim is narrower than the original project statement. It is also stronger: it says when adaptation should not happen, and it names the pairs where a confident label is a mistake.

## Why a conditional go is still justified

- The rank failures are concrete and testable on a CPU, with no new dependency beyond NumPy and, later, a local MuJoCo install.
- The workstation already runs PyTorch 2.14 with CUDA on the RTX 5070 Ti. Phase 1 does not need that GPU for the primary method. The GPU is reserved for the small residual baseline if it is run at all.
- No checked archival paper reports the post-switch cost of writing a wrench into a mass ratio on a planar quadrotor with an explicit ambiguous decision. That absence is the gap. It is a gap next to a crowded field, which is why the go is conditional on the experiment and not a claim of an empty field.
- The principal investigator's computer-vision background matches Phase 2, where a second sensing channel is the intervention that splits state-dependent perception bias from unmodeled dynamics. It does not match a Phase 1 vision foundation model, and the protocol does not build one.
- Simulation-only work can support a learning-for-dynamics or control paper if the rank statements are real. It is a weak RSS or CoRL paper if the only evidence is tracking under a fixed disturbance. The venue order in the novelty matrix follows that distinction.

## Conditions

The go remains in force only while all of the following are true.

1. The attributor is the hypothesis library and the singular-value gate. It is not replaced by a classifier trained on cause labels.
2. Ground truth stays behind the leakage barrier in [PHASE00_EXPERIMENT_PROTOCOL.md](PHASE00_EXPERIMENT_PROTOCOL.md).
3. The five proof obligations in the identifiability note are written down before attribution accuracy is quoted.
4. Success gates 1–5 in the protocol are applied as written. Gate 3, the S1 post-switch comparison, is mandatory.
5. A further literature pass looks specifically for an archival treatment of the bias–wrench kernel, the \((\alpha/m,\alpha/I)\) coordinate, and a cause-switch cost. Finding one flips this decision.
6. System Python and the existing CUDA PyTorch install are left unchanged. MuJoCo, if added, goes into a project-local virtual environment.

## Flip to NO-GO

Change the decision to NO-GO, and stop the line, if any one of these happens.

- An archival paper already reports the replacement claim on a quadrotor or an equivalent control-affine mechanical system.
- The analytical rank checks do not match the kernels derived in Phase 00. The formulation would then be wrong, and coding a controller on top of it would not repair it.
- Gate 1 fails after the excitation specified in the protocol. The library cannot attribute the cases it was built to attribute.
- Gate 3 fails. Lumped residual adaptation matches or beats selective abstention after the wrench disappears. The reason to avoid a wrong write is then absent on this plant.
- The only way to make the gates pass is to give the method the cause label, the MuJoCo state, or thresholds tuned on the test seeds.

A failed gate 3 with a successful gate 1 may be written up as a negative result. That write-up is optional and short. It is not a reason to move the same method into CARLA or Isaac Lab.

## Phase 1, permitted work

1. Symbolic or numerical rank checks for the five proof obligations.
2. The analytical twin and the hypothesis tests.
3. The baselines B0–B6, including the capped MLP residual.
4. The MuJoCo planar cross-check of the pre-registered subset.
5. The targeted novelty search in condition 5.

## Phase 1, excluded work

- A manuscript, related-work section drafted as a paper, or a results table with invented numbers.
- Isaac Lab, CARLA, navigation stacks, and manipulation with contact, until the stop rules are evaluated.
- Training a vision model, a foundation policy, or a large world model.
- Installing packages into `C:\Python314\python.exe`.
- Treating Yadav et al., Mei et al., Zhou et al., or Glushchenko and Lastochkin as archival baselines. They are preprints in this audit. Re-check their status before a camera-ready related-work section.

## Venue plan if the gates pass

1. First: L4DC, CDC, or ACC, aimed at a later journal version in IEEE TCST or Automatica, with the rank analysis as the lead contribution and the planar experiment as support.
2. Second, and only with the MuJoCo sign-preserving S1 result: RSS or CoRL 2027. The paper has to say, in the introduction, that the contribution is the abstention rule under non-identifiability, not a new agile controller.
3. Not a first target: CVPR, ICCV, or a driving workshop. There is no visual claim in Phase 1.

## Implication for the original brief

The philosophy is right and the mechanism was overstated. Physical intelligence should not absorb every residual into the same correction. On the models checked here, it also cannot read the cause off the residual. The research that survives is the boundary between those two facts, measured by what a wrong adaptation costs after the world changes.
