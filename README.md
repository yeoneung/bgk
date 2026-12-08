# Learning stochastic transition operators for a BGK particle system

Experiment and numerical-reporting code for the paper by Minseok Kim, Sungjun Son, Donghyun Lee and Yeoneung Kim, prepared for *Computer Methods in Applied Mechanics and Engineering* (CMAME). Code revision: **8 December 2026**.

One trained model takes an input particle cloud, particle count, collision rate and time interval and generates a future cloud. The same weights are reused when a generated cloud becomes the next input. The consolidated study tests transfer across particle counts, initial-field classes and collision rates, collective fluctuations, and repeated short-time transitions.

This repository matches the **8 December 2026 CMAME manuscript: fifteen tables and eight figures**. The main training campaign (`operator_consolidated_20261119`) is preserved. Independent physical-observable and query-cost confirmation (`utility_20261204`) reuses its final weights, with new initial fields and uncontended timings. The later fixed-weight confirmation reuses three completed model D fits, adding energy/momentum mean matching, and the original A fits for corrected symmetry-based composition. Confirmation performs no training; the original A/B/C study remains separate.

## Repository layout

- `experiments/consolidated/`: the original simulator, model, training, inference, evaluation and saved-kernel analysis sources; A/B/C protocol; chronological seals; checkpoint hashes; software environment; and required vendor modules.
- `reporting/`: immutable numerical inputs, CPU reaggregation, all fifteen table renderers and all eight figure scripts, with expected outputs copied from the CMAME submission.
- `reporting/experiments/utility_20261204/`: confirmation generation, raw-distance replay and clean CPU/GPU benchmarking interfaces, byte-identical to the submission code. The exact executed benchmark source is retained.
- `reporting/data/utility/`: the nine-field/eighteen-query protocol, saved physical coefficients and scalar-observable samples, initial clouds and all 684 clean timing observations. The same nine fields are reused across the two query regimes.
- `reporting/experiments/extension/`: corrected anchored inference, new-field generation/evaluation, CPU audit and independent D20 training launcher. Its full numerical archive supplies the six fixed checkpoints and new trajectories.
- `reporting/data/extension/`: pre-data protocol/source/checkpoint seal, independent field and composition results, paired field-bootstrap analysis and saved energy-projection inputs.
- `SOURCE_MANIFEST.json`: SHA-256 hashes of the published files and their local source counterparts.
- `reproduce.py`: CPU verification and reporting commands.

## Reproduce the numerical tables and figures on a CPU

Use Python 3.12 or later. The reporting requirements record the versions used for the published outputs.

```bash
python -m pip install -r reporting/requirements.txt
python reproduce.py verify
python reproduce.py report
```

`report` reaggregates 20,403 main-campaign records into 3,831 conditions, recalculates 972 new observable/budget estimates and 126 physical-precision checks, regenerates fifteen tables and eight figures, and verifies the expected file hashes. It does not simulate trajectories, use a GPU or fit a model. `tables` and `figures` run those stages separately. Outputs are under `reporting/data/` and `reporting/assets/`.

The copied reports retain signed finite-sample estimates, original thresholds and separate continuation/input resampling. Overlapping subsets, particle counts and training seeds are not additional independent initial fields. Frozen author-review fields record historical provenance; software verification does not grant scientific author approval. The authors confirmed scientific review of the additional field, composition and query-value results on 8 December 2026.

## Independent physical prediction and query value

The same fixed operator predicts bulk-velocity and total-energy fluctuations on new clouds. At an untrained count N=1024 and collision rate 10, all three trained A models satisfy the original distribution/density/energy precision criteria on the same six of nine inputs. The first trained A model's 64-cloud GPU queries are **7.80–7.94 times faster** than the fastest tested 16-path CPU reference configuration, selected among 1, 8 and 16 workers. These are hardware-specific query comparisons and exclude data generation/fitting. The training-only break-even is about 2,500 repeated endpoint queries.

Across all nine inputs and three trained models, **64 generated clouds versus 16 reference paths** give mean inputwise MSE ratios **0.722 for the primary bulk-velocity observable** and **0.393 for secondary energy**, with resampling 95th percentiles 1.09 and 0.601. An exact-law sampler at these budgets would give 0.25. At equal 16-cloud budgets, the corresponding mean ratios are 1.306 and 1.159. All field classes, training seeds, operational budgets and cases outside the accuracy criteria are retained. The nine new fields also test fifteen-call composition to time ten; its first-fit accuracy-qualified query advantage is 1.84–1.87 times. The six original cost queries remain separately reported.

The confirmation protocol was fixed after screening saved continuations and before generating the new fields. Timings compare the same inputs under the stated accuracy criteria, with randomized method order, seven GPU/parallel-CPU repeats and three single-thread CPU repeats per input. Complete particle/physical-coefficient output, transfer and scheduling are included; loading, compilation and pool creation are warmed.

Confirmation commands, from the repository root, require an extracted original numerical archive for model sources and checkpoints:

```bash
python reporting/experiments/utility_20261204/generate.py all --campaign /path/to/operator_consolidated_20261119 --output /path/to/fresh_confirmation
python reporting/experiments/utility_20261204/score_raw.py --campaign /path/to/operator_consolidated_20261119 --raw /path/to/fresh_confirmation --output /path/to/fresh_confirmation/full-metrics.json
python reporting/experiments/utility_20261204/benchmark.py --campaign /path/to/operator_consolidated_20261119 --output-dir /path/to/fresh_timing
```

Generation and raw-distance evaluation use CUDA; the reference uses eight CPU workers. No field-family label is supplied to the trained model. Benchmarking checks for competing workloads and refuses to replace an existing timing seal. The experiment folder's README records the complete numerical environment and interfaces. CPU reporting reaggregates saved distributional-distance diagnostics; `score_raw.py` regenerates them from raw arrays.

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

**Raw continuation trajectories, fitted weights and pairwise distance kernels are supplied separately.** This Git repository includes the compact saved inputs needed for CPU table/figure replay, including new confirmation initial clouds and physical-observable arrays.

- `operator_consolidated_20261119.zip`: 5,777,329,480 bytes; SHA-256 `1d18ac7b043109f8579b9b89ad002bc8f7e2f15afd75aaffc8c6ffa695919697`. Original training/validation/test arrays, model sources and checkpoints; unchanged.
- `operator_utility_20261204.zip`: 1,449,186,222 bytes; SHA-256 `227c20fa0e8fd453fea56bbd65e2e8fe4fdd7dd687977a364c4be33573da4f5d`. Discovery/independent-confirmation arrays and clean submission timings. Earlier shared-load timings remain historical records and are not the article benchmarks.

- `operator_extension_20261204.zip`: 942,883,605 bytes; SHA-256 `2c42d3041066d95b4f12a704ce64aecf59069228c64c0be076d3f0efce6330fb`. Fixed-checkpoint field prediction and anchored-composition confirmation trajectories and checkpoints.

The full numerical archives are available from the corresponding authors. This repository contains the compact inputs needed for CPU table and figure reproduction.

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

## Fixed-weight physical-field and composition confirmation

The independent extension uses all three trained A models and all three existing model D models to predict 18 new endpoint fields and nine separate long-horizon fields. Model D fixes the energy/momentum mean-matching weights at 20. Its new-field comparison does not replace the primary A/B/C study or the A query-cost measurements.

Corrected composition uses a retained initial mean/thermal-scale anchor. For a current cloud with mean m, scale s and a=s/s0, its inverse position shift is `(m-a*m0)*h`. The earlier exploratory `(m-m0)*h` formula is preserved only in the historical source; it is not the confirmed symmetry transformation. A shared-random-tape reference test and a saved-array NumPy audit accompany the numerical archive.

After extracting `operator_extension_20261204.zip`, run `python run.py verify`, `python run.py evaluate`, and `python run.py report`. `sample.py` accepts an arbitrary input cloud without a field-class label; `--compose --anchored` applies anchored composition. Independent D20 fitting into a fresh directory is documented by `train_field_matching.py`; it requires the original full training corpus.

The article uses **model D** for the checkpoint family named **D20** in the
unchanged numerical archives. Its mean energy-field prediction and anchored
composition are plotted separately. Numerical table values and plotted
arrays match the confirmed results; captions and labels follow the current manuscript. Table captions are shared through
`reporting/data/table-captions.json`.
