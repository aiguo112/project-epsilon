# Phase 00 — Environment Selection

Project Delta. Audit date: 2026-12-15.

## 1. Selection

**Primary environment: a planar quadrotor in MuJoCo, with an analytical twin that uses the same nominal equations.**

The analytical twin is the instrument for the rank proofs. MuJoCo is the robotics environment among the five candidates. The controller under test always uses the analytical nominal model. When the plant is MuJoCo, integrator differences are labeled unmodeled dynamics (hypothesis H9), not hidden inside the nominal map.

The other four candidates are deferred. None of them is a better place to test equivalence classes.

## 2. Constraints

- No physical robot is available. Hardware transfer is out of scope for the first paper.
- The workstation is Windows, with an NVIDIA GeForce RTX 5070 Ti (16 GB) and a working PyTorch CUDA install. The README records the versions. Phase 00 did not install MuJoCo.
- The scientific object is a residual of a physical model. A perception network at the start would confound that object with representation error.
- The first results are rank conditions and short closed-loop rollouts. They do not need thousands of parallel robots.
- Reproducibility means a deterministic plant, a declared integrator, and a seed list.

## 3. Comparison

Scores are 1 (poor fit for this project) to 5 (strong fit). They judge Phase 1, not the simulators in general.

| Criterion | MuJoCo manipulation | Mobile navigation | Quadrotor simulation | CARLA | Isaac Lab |
| --- | --- | --- | --- | --- | --- |
| Reproducibility of a declared plant | 4. MuJoCo is deterministic given the model and step. Contact parameters still move residuals. | 2. Localization and the map dominate the residual. | 5. A planar rigid-body model can be specified completely. | 2. Traffic and scenario logic add variance unrelated to the seven causes. | 4. GPU physics can be pinned, and the stack is large. |
| Implementation cost on this machine | 4. `mujoco` 4.1.0 on PyPI declares Python \(\geq 3.11\) and Apache-2.0. It was not import-tested in Phase 00. | 3. A kinematic model is cheap. A navigation stack is not the question. | 5 as an analytical planar model. 4 as a MuJoCo planar model. | 2. A driving simulator is a large dependency for a residual study. | 2. Isaac Lab 3.0 documents Windows 11 and Python 3.12, with a Windows driver floor of 580.88. This machine's driver is 610.88. The stack is separate from the verified Python 3.14 interpreter. 16 GB is the documented VRAM floor for Isaac Sim rendering. |
| Value for the identifiability question | 2. Contact makes several causes produce the same wrench. That is a later stress test. | 2. Pose error is dominated by perception and geometry. | 5. Thrust, torque, mass, inertia, delay, bias, and wind have different columns, and the non-identifiable pairs are explicit. | 1. The causes of interest are not the native factors of a driving episode. | 3. The same quadrotor could be built here, at much higher setup cost. |
| Hardware and runtime | 5. One vehicle, CPU. | 4. | 5. | 3, if vision rendering is on. | 3. Useful when the experiment needs parallel robots or cameras. Phase 1 does not. |
| Room to add perception later | 4. | 5. Navigation is a perception problem. | 4. A second channel is enough to test the two-sensor split. | 5. Vision is native and would dominate the paper. | 5. Multi-modal sensing is a stated purpose of Isaac Lab [mittal2025isaaclab]. |
| Risk of confounding the claim | High. Contact residuals are not in the Phase 00 library. | High. | Low on the analytical twin. Moderate in MuJoCo, and that gap is a labeled condition. | High. | High operational cost before any scientific gain. |

### MuJoCo manipulation

MuJoCo is a physics engine built for model-based control, with a public Python binding [todorov2012mujoco]. Manipulation is the wrong first plant. A contact force, a mass error, and an actuator bias can share a joint-torque signature. De Luca and Mattone already treat unexpected contact as something an actuator-fault detector must not confuse with a motor fault [deluca2004adapt]. That ambiguity is worth studying after the contact-free library is validated.

### Mobile navigation

Navigation residuals mix localization, map error, wheel slip, and delay. The project would need a perception frontend before the process-versus-measurement split is tested on a model that is actually trusted. Deferred.

### Quadrotor simulation

This is the selected class of plant. A planar quadrotor has a force channel and a torque channel, which is the minimum needed for the \((\alpha/m,\ \alpha/I)\) argument. It is underactuated, so the controller is not a fully actuated inverse. Residual and adaptive flight controllers exist to compare against, including Neural-Fly [oconnell2022neuralfly], online KNODE-MPC [jiahao2023online], and meta residual MPC on a 2D quadrotor [mei2025meta].

Those papers are baselines for tracking under lumped mismatch. They are not attribution baselines. Their published numbers are not scores on our plant. The protocol reimplements the comparison.

Gym-pybullet-drones is a quadrotor environment with an archival IROS paper [panerati2021drones]. The current project README, checked on 2026-12-15, lists Ubuntu and macOS as the tested platforms and notes that PyBullet has no prebuilt wheel beyond Python 3.10. This workstation's scientific interpreter is Python 3.14 on Windows. PyBullet is the wrong dependency. The quadrotor lives in MuJoCo or in NumPy.

### CARLA

CARLA was set aside on scientific grounds, before installation. A driving stack's prediction error depends on perception, traffic, and the planner. Isolating actuator degradation from a vision bias inside that stack is a later paper, and only if the planar study produces a method worth transferring. Domain randomization for visual transfer is established [tobin2017domain] and is not the claim. This audit did not re-verify the current CARLA Windows installer.

### Isaac Lab

Isaac Lab is the GPU-parallel successor to Isaac Gym for multi-modal robot learning [mittal2025isaaclab]. The installation document checked for release 3.0 states Windows 11 support, Python 3.12 managed by its own environment, and a Windows NVIDIA driver requirement of 580.88 or newer. Driver 610.88 satisfies that floor. Isaac Sim rendering documentation lists 16 GB as a minimum VRAM figure and warns that camera-heavy scenes may need more. `nvidia-smi` reports 16303 MiB on the RTX 5070 Ti.

Isaac Lab is feasible later and it is the wrong primary environment now. The identifiability obligations are symbolic rank checks and single-vehicle rollouts. A second Python stack, a large asset cache, and GPU-parallel training do not answer them. Isaac remains the candidate host if a follow-on study needs many randomized vehicles or onboard cameras.

## 4. Primary stack

| Piece | Choice | Role |
| --- | --- | --- |
| Analytical twin | NumPy/SciPy implementation of the formulation note | Rank checks and the cause-switch comparison |
| Robotics plant | MuJoCo planar quadrotor, one body, two thrusters, contacts unused | Cross-simulator replication. Integrator mismatch is H9 |
| Nominal predictor | The analytical map, including when the plant is MuJoCo | Stops the predictor from sharing MuJoCo's integrator |
| Controller | Cascaded PD, or one linear MPC used for every baseline. Frozen before test seeds | The method is the write rule |
| Observation | \(y\) only. MuJoCo `data.qpos` is not a controller input | Leakage control |
| Evaluation log | Ground truth written by the plant wrapper | Metrics only |
| GPU | Unused by the primary method | The 5070 Ti is available for the capped MLP baseline and is not a reason to start in Isaac |

MuJoCo, when Phase 1 begins, is installed into a project-local virtual environment. If the 4.1.0 wheel cannot be imported on Python 3.14, the virtual environment is recreated with a Python the wheel supports. The system interpreter that holds torch 2.14.0+cu130 stays as it is.

## 5. Vehicle scale

Parameters are frozen in a config file before test seeds are drawn. The intended scale is a small research quadrotor, with mass on the order of a few tens of grams and arm length on the order of a few centimeters, so the protocol's error thresholds are readable. Those phrases are planning scales, not measurements of a commercial airframe. Changing the numbers after test seeds exist is a protocol amendment.

## 6. Deferred order

1. The same attribution rule on the MuJoCo plant with an intentional contact, to see whether H9 fires instead of a false mass-ratio write.
2. A second observation channel, specific force or a simple camera, to split state-dependent perception bias from unmodeled dynamics. This is the first use of a vision model, and it is still not CARLA.
3. Isaac Lab, if the single-vehicle result is positive and the next question needs parallel domain variation or onboard rendering.
4. CARLA or mobile navigation, as a transfer study of a method that has already survived the cause-switch test.
