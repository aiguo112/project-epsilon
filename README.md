# Project Delta

Discrepancy-driven adaptive physical intelligence. Phase 00 is a feasibility audit for a 2027 paper. It does not contain a controller, a trained model, or experimental results.

## Decision

**CONDITIONAL GO.**

The original claim, that a one-step residual identifies which of perception error, sensor noise, delay, disturbance, parameter error, actuator degradation, or unmodeled dynamics is active, is false for a fused state. Those sources form equivalence classes. Several published lines already lump residuals, isolate faults, or adapt one preselected block.

The project continues only under a narrower claim: update a structured parameter when the residual class is a singleton and its regressor is excited; otherwise keep the nominal parameters and reject a lumped disturbance. The paper exists if that abstention reduces post-switch tracking error relative to generic residual adaptation. If it does not, stop.

The decision, the kill criteria, and the venue order are in [docs/PHASE00_RESEARCH_DECISION.md](docs/PHASE00_RESEARCH_DECISION.md).

## Phase 00 record

| Document | Contents |
| --- | --- |
| [docs/PHASE00_LITERATURE_AUDIT.md](docs/PHASE00_LITERATURE_AUDIT.md) | Verified literature, 1984–2026, and the boundaries of each line |
| [docs/PHASE00_NOVELTY_MATRIX.md](docs/PHASE00_NOVELTY_MATRIX.md) | What existing methods do, and the claim language that is unsupported |
| [docs/PHASE00_MATHEMATICAL_FORMULATION.md](docs/PHASE00_MATHEMATICAL_FORMULATION.md) | Plant, two residuals, hypothesis library, write rule |
| [docs/PHASE00_IDENTIFIABILITY_ANALYSIS.md](docs/PHASE00_IDENTIFIABILITY_ANALYSIS.md) | Kernels, ratios, interventions, proof obligations |
| [docs/PHASE00_ENVIRONMENT_SELECTION.md](docs/PHASE00_ENVIRONMENT_SELECTION.md) | Why the primary plant is a planar quadrotor in MuJoCo |
| [docs/PHASE00_EXPERIMENT_PROTOCOL.md](docs/PHASE00_EXPERIMENT_PROTOCOL.md) | Method, baselines, leakage barrier, pre-registered gates |
| [literature/references.bib](literature/references.bib) | Records opened for this audit |

## Environment checked on 2026-12-15

No system-wide package was installed or upgraded.

| Item | Observed value |
| --- | --- |
| OS | Windows |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16303 MiB, driver 610.88, CUDA UMD 13.3 |
| Scientific interpreter | Python 3.14.3 at `C:\Python314\python.exe` |
| PyTorch | 2.14.0+cu130. `torch.cuda.is_available()` is true. A 1024×1024 CUDA matmul completed on the RTX 5070 Ti |
| Already importable | NumPy 2.4.4, SciPy 1.17.1, Matplotlib 3.10.8, SymPy 1.14.0, Gymnasium 1.3.0 |
| Not importable there | MuJoCo, PyBullet, `python-control`, Stable-Baselines3 |
| Other interpreters | Anaconda base has no PyTorch. Python 3.10 has PyTorch 2.12.0+cpu only. Do not use those for GPU work |

Phase 1 installs MuJoCo only inside a project-local virtual environment. `requirements-phase00.txt` records what was already present. `requirements-phase1.txt` is the future local install and was not applied. MuJoCo 4.1.0 on PyPI declares Python \(\geq 3.11\). If that wheel does not import on Python 3.14, recreate the local environment with a supported interpreter. Leave `C:\Python314\python.exe` alone: it is the verified CUDA stack.

Isaac Lab 3.0 documents Windows 11 support with Python 3.12 and a Windows driver at or above 580.88. Driver 610.88 meets that floor. Isaac Lab is not the Phase 1 environment. The reasons are scientific and are written in the environment note. Gym-pybullet-drones is a poor match for this Windows and Python 3.14 machine; its current README lists Ubuntu and macOS, and PyBullet wheels stop at Python 3.10.

## Repository layout

```
docs/                         Phase 00 audit
literature/references.bib     Verified citations only
src/delta/                    Package marker. No algorithm yet
requirements-phase00.txt      Versions already on the machine
requirements-phase1.txt       Not installed
```

Ground truth from any future simulator stays out of `src/delta`. The barrier is specified in the experiment protocol. The oracle baseline, when it exists, lives in an evaluation harness that this package does not import.

## What this checkout deliberately omits

- A manuscript.
- Experimental numbers.
- A neural attributor.
- Training runs.
- A license choice. Add one before any public release.

## Next work, if the conditional go is accepted

Discharge the five rank obligations on the analytical model, then implement the protocol. Re-check the three preprint neighbors (Yadav et al. 2026, Mei et al. 2025, Zhou et al. 2025) for archival publication before describing them in a paper.
