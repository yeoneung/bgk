# Independent observable prediction and query value

This confirmation reuses the original final A/B checkpoints. It performs no fitting.
The new fields, sample banks, discovery/confirmation split and all seed-level
outcomes are retained. The article uses **clean** timings, not the earlier
shared-load measurements.

From `CMAME_SUBMISSION`, CPU replay of the saved-array results is:

```powershell
python reproduce.py utility
python reproduce.py report
```

This recalculates 972 observable/budget estimates and the physical-field MSE
diagnostics, reaggregates the saved distributional-distance diagnostics, and
draws the physical-uncertainty/cost figure. It requires no CUDA or checkpoint.
Distributional diagnostics are regenerated from raw positions/velocities by
`score_raw.py`, not recomputed by CPU report replay.

For fresh numerical generation, extract the unchanged
`operator_consolidated_20261119.zip` beside this submission folder. Its directory
provides frozen simulator/model sources, feature directions and final checkpoints.
Use a **fresh** output directory:

```powershell
python experiments/utility_20261204/generate.py all --campaign ../operator_consolidated_20261119 --output ../utility_repeat
python experiments/utility_20261204/score_raw.py --campaign ../operator_consolidated_20261119 --raw ../utility_repeat --output ../utility_repeat/full-metrics.json
```

`generate.py inputs` verifies regenerated inputs against the supplied arrays.
`reference` and `models` can run separately. Reference generation uses eight CPU
workers; model generation and raw distance evaluation require CUDA. No family
label is supplied to the fitted operator. Checkpoint and source hashes are checked.

For a new isolated benchmark, first stop competing research workloads, then run:

```powershell
python experiments/utility_20261204/benchmark.py --campaign ../operator_consolidated_20261119 --output-dir ../utility_timing_repeat
```

The benchmark refuses to overwrite an existing seal. It checks quiescence, pins
all eighteen inputs, the A_seed0 checkpoint, operational budgets and measurement
order, and uses the same reference random tapes across CPU worker counts.
CPU8/CPU16 and GPU16/GPU64/GPU256 have seven repeats; CPU1 has three. Particle-cloud
output, physical coefficients, device transfer, scheduling and IPC are timed;
loading, compilation and worker-pool creation are warmed and excluded. The fastest
CPU reference median is selected per input, as specified before measurement.

`benchmark_executed.py` is the exact source used for the submitted measurements.
The public `benchmark.py` subsequently added only a required fresh output-directory
argument so a repeat cannot replace the sealed submission data. The executed source
hash is verified during CPU reporting. This interface change does not alter the
sampling or timing loop.

The companion `operator_utility_20261204.zip` includes the original discovery and
independent-confirmation arrays and the new clean timing records. Its historic
shared-load timings are not article benchmarks. Earlier manuscript read-only
checks in that historical record describe the state before the user-authorized
article update; current article integrity is checked by `reproduce.py verify`.

The new scientific material awaits author review independently of the previously
completed review. Existing approvals are preserved in `author_metadata.json`.
