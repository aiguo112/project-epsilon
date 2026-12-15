# Phase 00 — Literature and Novelty Audit

Project Delta. Audit date: 2026-12-15.

Every citation in this note is in [literature/references.bib](../literature/references.bib). Each record was opened on a publisher page, a DOI resolver, an arXiv page, an author-maintained page, or the authors' own citation block. Preprints are labeled. Papers that were not opened are not cited. In particular, this pass did not add a verified bibliographic entry for PETS, Gaussian-process MPC, DreamerV1/V2, domain-randomization follow-ups beyond Tobin et al., or a dedicated active-fault-diagnosis monograph. Those lines are real; they are omitted here rather than reconstructed from memory.

The audit question is narrow. Does any verified method already (i) assign a one-step physical residual to an equivalence class drawn from perception bias, sensor noise, delay, external disturbance, physical parameters, actuator degradation, and unmodeled dynamics, and (ii) update only a singleton class, abstaining into a lumped compensator otherwise? The answer, on the records below, is no. The neighboring answers are mature. A paper that claims "residual attribution" or "selective adaptation" as a phrase, without the equivalence-class restriction, is not a new result.

## 1. Physical intelligence and embodied policies

Current robot foundation models map observations and instructions to actions. \(\pi_0\) is a vision-language-action flow model trained across embodiments [black2025pi0]. Diffusion Policy represents a visuomotor policy as action diffusion [chi2023diffusion]. Champion-level drone racing couples a perception frontend to a policy learned in simulation [kaufmann2023champion]. Perceptive quadruped locomotion fuses exteroception and proprioception inside a policy [miki2022perceptive].

These systems treat mismatch by data and architecture. They do not maintain a nominal physical parameter vector, compare structured causes of a dynamics residual, or refuse to adapt. They are context for the phrase "physical intelligence." They are not baselines for the Phase 1 claim. Using one of them as the plant would make attribution depend on a representation this project has not analyzed.

World models learn a predictor and plan inside it. DreamerV3 is the verified archival example [hafner2025dreamer]. Its prediction error trains the model. It is not a diagnosis of why the prediction failed. A latent context variable, as in context-aware dynamics models, improves prediction across environments by inferring a context from recent transitions [lee2020cadm]. The context is whatever helps the next-state loss. It is not required to align with mass, delay, or sensor bias, and the training signal in simulation uses the context that the environment generated.

## 2. Residual learning

Residual methods add a correction on top of a controller or a physics model.

- Residual reinforcement learning superposes a learned action on a feedback controller [johannink2019residual]. The residual is a policy term. It is not attributed to a component of the plant.
- Neural-Fly learns a wind-invariant aerodynamic basis offline and adapts a low-dimensional coefficient vector online, with a composite adaptive law and a stability argument [oconnell2022neuralfly]. The discrepancy is assumed to be aerodynamic. Perception bias, actuator delay, and inertial parameter error are outside the representation that is allowed to adapt.
- Rapid motor adaptation encodes environment factors into a latent vector and trains an adaptation module to estimate that latent from recent state-action history [kumar2021rma]. The paper states the design choice directly: the module estimates the extrinsics that should change the behavior, rather than the environment parameters a system-identification procedure would recover. Deployment on the Unitree A1 is zero-shot from simulation. The latent is not an equivalence class over causes.
- Online KNODE-MPC continuously updates a neural residual inside quadrotor model-predictive control, in simulation and on a physical platform [jiahao2023online]. The residual is one learned dynamics correction.
- Meta-learned neural residual MPC adapts that correction from few gradient steps. The checked experiments are a Van der Pol oscillator, a cart-pole, and a 2D quadrotor, all in simulation [mei2025meta].
- Random-Fourier residual MPC for legged locomotion learns one residual dynamics model online and provides a regret statement against a clairvoyant residual [zhou2025legged]. The residual stands in for modeling error and external disturbance together. The arXiv comment names IEEE Robotics and Automation Letters; this audit did not confirm a volume, so the paper is cited as a preprint.
- ASAP learns a delta action so that a simulator reproduces real humanoid trajectories, then fine-tunes the policy in that corrected simulator [he2025asap]. The delta compensates a lumped sim-to-real gap. It is not a test among sensors, delay, parameters, and actuators. The RSS record is archival. The author list in the local bibliography is truncated to names confirmed on the public pages.
- A 2026 preprint decomposes Euler–Lagrange mismatch into an inertia correction, the induced Coriolis term, and a generalized-force residual, then adapts only the force residual online [yadav2026selective]. This is the closest architectural neighbor. The selection is fixed by the authors: the mechanical block is frozen and the force block is updated. The method does not decide, from data, whether the residual is a sensor bias, a delay, a payload, or a wrench, and it does not abstain. It is a preprint (8 June 2026), so it is prior art for novelty and it is not yet an archival result.

A September 2026 survey organizes physics-embedded robot learning into physics-guided inputs, physics-encoded architectures, and physics-informed losses, and it reviews residual corrections of nominal models as an established pattern [piccinini2026survey]. The survey also states the tradeoff this project has to live with: a stronger physics prior can improve interpretability and can also refuse phenomena outside the prior. Our hypothesis library has that limitation by construction. H9, the unmodeled-memory class, is there so the library can fail visibly.

**Boundary.** Residual learning already minimizes future prediction or tracking error under lumped mismatch. It does not answer which component is allowed to change.

## 3. Adaptive control and system identification

Composite adaptation uses tracking error and prediction error together so that robot inertial parameters converge under sufficient excitation [slotine1989composite]. Multiple-model adaptive control maintains a set of models, selects among them, and proves stability for linear set-point problems [narendra1997multiple]. Both are selective in a real sense: parameters move, or a model is chosen from a bank.

Ljung's identification text is the reference for the closed-loop obstacle: when the input is produced by feedback, correlation between the input and the noise biases naive parameter fits, and identifiability depends on the experiment design [ljung1999system]. Sparse identification recovers a sparse vector field from a library of candidate functions [brunton2016sindy]. Sparsity is a model-selection principle. It is not, by itself, a separation of sensor bias from process disturbance, because both can be sparse in a rich library.

A 2024 preprint combines a high-gain torque observer with an instrumental-variable extension of dynamic regressor extension and mixing, aimed at parameter convergence while an external torque acts on an Euler–Lagrange robot [glushchenko2024composite]. The disturbance is modeled as an external torque. Measurement bias and delay are not competing hypotheses. The instrumental-variable construction is directly relevant to our closed-loop regressors and is a required baseline.

**Boundary.** Classical adaptation can select parameters or switch models. The models in these papers are process models. They do not include a measurement-bias hypothesis that is forbidden from writing into the mass.

## 4. Disturbance observers

Disturbance-observer-based control and active disturbance rejection estimate a total disturbance and cancel it [chen2016dobc, han2009adrc]. Chen, Yang, Guo, and Li state the modeling choice in the survey: disturbance and uncertainty are lumped, and the observer estimates that total effect. Han's ADRC derivation treats the unknown \(f(x, w, t)\) as one extended state. This is the right baseline, and it is the wrong attribution. Lumping is rational when the cause is not identifiable or when only cancellation matters. It is costly when a transient disturbance is written into a parameter that persists, which is the post-switch comparison in the protocol.

**Boundary.** Observers in this family are designed to avoid the attribution this project wants. Beating them on tracking while a single cause is constant would not support the claim. Beating them after the cause changes, or showing that they are safer when the class is ambiguous, would.

## 5. Fault detection, isolation, and recovery

Model-based fault diagnosis already defines detection, isolation, and identification as three different tasks, and it already generates residuals whose structure is meant to be sensitive to one fault and insensitive to others [gao2015survey, frank1990fault, chow1984analytical]. Chow and Willsky formulate robust residual generation in the parity space. Analytical redundancy is the ancestor of \(\Delta\).

Reconfigurable fault-tolerant control then changes the controller after a fault decision [zhang2008reconfigurable]. De Luca and Mattone go further for manipulators: an adaptive scheme based on generalized momenta isolates actuator faults while parameters are still moving, including concurrent motor faults on a planar arm [deluca2004adapt]. The author-hosted PDF was read. An IEEE Xplore record was not opened, so the venue is taken from the authors' URL path rather than from Xplore.

**Boundary.** Isolation inside a specified fault set is established. The usual fault model is an additive or multiplicative actuator fault, sometimes with parametric uncertainty treated as a nuisance. The seven-way library adds measurement bias, delay, noise, and unmodeled memory as outputs of the decision, including the output "ambiguous," and it forbids a process-parameter write when the winning class is a measurement class. That restriction is not what the FDI surveys claim. It is also close enough to FDI that the paper must present itself as a specialization with a closed-loop cost, not as the invention of residual isolation.

Gao, Cecati, and Ding note that active fault diagnosis, which uses auxiliary inputs to separate faults, is a distinct family covered in another part of their survey [gao2015survey]. This audit did not open that second part. The intervention table in the identifiability note should be read as a plant-specific member of that family.

## 6. Online dynamics adaptation and sim-to-real

Section 2 listed the online residual controllers. Sim-to-real work reduces the gap by randomizing the simulator [tobin2017domain] or by learning a correction from real rollouts [he2025asap]. Domain randomization produces a policy that tolerates a range of parameters. It does not, at deployment, decide which parameter changed. ASAP's delta is learned because system identification and domain randomization were judged insufficient for agile humanoid motion. The delta remains one correction channel.

Neural-Fly is the strongest checked example of structured online adaptation on a flying vehicle, and it includes physical experiments in wind [oconnell2022neuralfly]. Its representation is wind-specific by design. A Phase 1 result on a planar quadrotor that only rediscovers coefficient adaptation for a wrench would be a weaker simulation of Neural-Fly.

## 7. Causal attribution and uncertainty

Causal representation learning separates statistical association from the effect of an intervention [scholkopf2021causal]. That distinction is why a probe is part of the method: a passive residual can be reproduced by more than one cause, and a dither that the noise does not determine can change the rank of the regressor. The checked paper is a position and survey article. It does not provide a robot controller, and Phase 1 should not cite it as an algorithm.

Uncertainty-aware learned dynamics are represented in this audit by the probabilistic motivation of the world-model and residual-MPC papers that were actually opened. A separate GP-MPC or deep-ensemble citation was not verified in this pass and is not used. The practical requirement is already plain: a point estimate of the winning hypothesis is not a decision. The margin \(J_{j^{\circ}} - J_{j^\star}\) and the regressor condition number are the Phase 1 uncertainty signals. They are classical. They match the problem. A Bayesian residual network is not justified until those signals are shown to be inadequate on the pre-registered ambiguous pairs.

## 8. Synthesis

| Theme | What the verified work already does | What it does not do, on the records checked |
| --- | --- | --- |
| Embodied policies and world models | Predict or act despite mismatch | Attribute the mismatch to a physical component |
| Residual and delta-action learning | Reduce prediction or tracking error with one correction | Refuse the correction when the cause is a sensor |
| Neural-Fly, RMA, latent context | Adapt a low-dimensional coefficient or latent quickly | Identify mass versus delay versus bias; RMA explicitly targets behavior, not parameters |
| Yadav et al. 2026, preprint | Freeze a mechanical block and adapt a force block | Choose the block from a cause test, or abstain |
| Composite and multiple-model adaptation | Update or switch process models, with stability results | Treat measurement bias as a competing write target |
| Disturbance observers and ADRC | Cancel a lumped total disturbance | Preserve a parameter that should outlive the disturbance |
| FDI and adaptive FDI | Isolate faults inside a specified set | Publish the seven-way equivalence classes for this observation model |
| Sim-to-real randomization and delta actions | Tolerate or reproduce a lumped gap | Decide which side of the interface is wrong |
| Causal representation learning | Separate observation from intervention | Provide the quadrotor rank conditions |

The gap that remains is small enough to state in one sentence. **No checked method returns the equivalence class of a planar-quadrotor residual across measurement, delay, wrench, inertial ratio, actuator effectiveness, and unmodeled memory, and then writes a parameter only when that class is a singleton.**

The gap is also small enough to miss. FDI, composite adaptation, and selective force residuals each cover part of the sentence. The defensible paper is the rank analysis plus a cause-switch experiment in which a wrong write is more expensive than a lumped compensator. A controller that only tracks better under a fixed unknown mass is already represented by the baselines above.

Monographs and papers that this audit discussed only in general terms, and therefore did not enter the bibliography, include \(\mathcal{L}_1\) adaptive control, parity-space textbooks beyond Chow and Willsky, and Gaussian-process MPC. They should be added in Phase 1 only after the same DOI or publisher check.
