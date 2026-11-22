# Learning stochastic transition operators for a BGK particle system

Experiment and numerical-reporting code for the paper by Minseok Kim, Sungjun Son, Donghyun Lee and Yeoneung Kim, prepared for *Mathematics and Computers in Simulation*.

One fitted model takes an input particle cloud, particle count, collision rate and transition lag and generates a future cloud. The same weights are reused when a generated cloud becomes the next input. The consolidated study tests transfer across particle counts, initial-field classes and collision rates, collective fluctuations, and repeated short-lag transitions.

This repository contains the **final consolidated V2 experiment** (`operator_consolidated_20261119`). Earlier development campaigns are not pooled into its reported results.

## Repository layout

- `experiments/consolidated/`: the original simulator, model, training, inference, evaluation and saved-kernel analysis sources; A/B/C protocol; chronological seals; checkpoint hashes; software environment; and required vendor modules.
- `reporting/`: immutable input-level numerical reports, CPU reaggregation, all eleven table renderers and all five figure scripts, together with their expected outputs.
- `SOURCE_MANIFEST.json`: SHA-256 hashes of the published files and their local source counterparts.
- `reproduce.py`: CPU verification and reporting commands.

## Reproduce the numerical tables and figures on a CPU

Use Python 3.12 or later. The reporting requirements record the versions used for the published outputs.

```bash
python -m pip install -r reporting/requirements.txt
python reproduce.py verify
python reproduce.py report
```

`report` reaggregates 20,403 input-level score records into 3,831 cells, regenerates eleven tables and five figures, and verifies the expected file hashes. It does not simulate new trajectories or train a model. `tables` and `figures` run those stages separately. Outputs are under `reporting/data/` and `reporting/assets/`.

The copied numerical reports retain signed finite-sample estimates, numerical-status records, original thresholds, and separate conditional and input-resampling diagnostics. Overlapping test subsets and fitted seeds are not independent initial-field samples. Creation-time author-review flags inside frozen numerical reports are historical provenance, separate from the subsequently completed author review of the paper.

## Run, train and evaluate the operator

The scientific source files are copied byte for byte from the consolidated experiment. They include:

| Task | Files |
| --- | --- |
| Initial clouds and physical controls | `common.py`, `prepare.py`, `reference.py` |
| Conditional transition and shared moments | `model.py`, `legacy_model.py`, `sampling.py` |
| Fixed-budget A/B/C fits | `train.py`, `run_training.py`, `retrain.py` |
| Endpoint, composition and spatial evaluations | `test.py`, `run_final.py`, `expanded_fields.py`, `integrator_check.py` |
| Statistical and computational diagnostics | `analyze.py`, `uncertainty.py`, `moment_floor.py`, `physical_moment_check.py`, `benchmark.py`, `cost_precision.py`, `replay_audits.py` |
| Input-cloud inference | `sample.py` |

Training and inference require a CUDA-compatible PyTorch installation. Exact software and hardware used in the study are recorded in `experiments/consolidated/environment.json`; experiment dependencies are listed in `requirements-full.txt` there.

**Raw training/test trajectories, fitted weights and saved score kernels are not stored in this Git repository.** The complete numerical archive is `operator_consolidated_20261119.zip` (5,777,329,480 bytes; SHA-256 `1d18ac7b043109f8579b9b89ad002bc8f7e2f15afd75aaffc8c6ffa695919697`). Repository deposit is pending. Until then, obtain the archive from the corresponding authors. No public download URL or DOI has been assigned here.

Extract that archive into a separate working directory, then run:

```bash
cd operator_consolidated_20261119
python reproduce.py verify
python reproduce.py report
python sample.py --input cloud.npz --output prediction.npz --rate 10 --times 0.05 0.2 0.4 --draws 64
python sample.py --input cloud.npz --output rollout.npz --rate 5 --times 1 2 5 10 --draws 64 --compose
python retrain.py --output ../independent_A0 --arm A --seed 0
```

An input NPZ supplies `x0,v0` (or `x,v`) arrays with shape `(N,3)`. Independent fitting requires a fresh output directory outside the extracted archive. The same procedure applies to arms B/C and seeds 1/2. Preserve the frozen archive; the retraining wrapper copies the required training/validation inputs and scientific sources to the new directory.

The Git checkout alone supports CPU numerical reporting. The full archive additionally supports trajectory verification, saved-kernel replay, inference and independent fitting. Timing records replay the original measurements; CPU reporting does not remeasure hardware performance. `probe_development.py` is a development-only utility requiring earlier models, and is not needed for any consolidated main result.

The empirical operating domain, physical-field precision and temporal-composition results should be interpreted under the fixed protocol and reference criteria. The code interface does not certify arbitrary clouds, arbitrary particle counts or arbitrary forecast horizons.
