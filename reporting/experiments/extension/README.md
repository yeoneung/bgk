# Independent fixed-weight operator confirmation

This campaign follows exploratory development on 4 December 2026. It preserves the
original consolidated campaign and all exploratory results. No training is performed:
all three original A and three completed D20 fits were fixed before new data existed.

The pre-data seal records protocol, source and checkpoint hashes. New field seeds use
two new role strings, independent of all prior training, validation and test fields.
There are 18 endpoint fields and nine separate composition fields. Fields are reused
across particle counts and rates, and remain the resampling clusters.

The anchored transform corrects the exploratory implementation: mapping
`v_c = m0 + (v-m)/a` back to physical velocities requires the position shift
`(m-a*m0)*h`, where `a=s/s0`. The earlier shift `(m-m0)*h` is incorrect for
nonzero initial mean when `a != 1`. A common-random-tape reference check is saved.
The anchor is retained as rollout context. Generated moments remain stochastic.
Equivalent rates and lags are not clipped; their ranges are reported.

## Reproduction

Use the package versions in the accompanying numerical archives (Python 3.12,
PyTorch with CUDA, NumPy and Numba).

```
python run.py verify
python run.py generate --workers 12
python run.py evaluate
python run.py report
```

Existing output files are reused. Delete or move a result only in an independent
working copy when a full fresh evaluation is required. `report` is CPU-only; model
sampling and conditional-law distances in `evaluate` use CUDA. The reporting archive
also supplies immutable report inputs and a saved-data figure script.

D20 adds the existing variance-corrected mean-density loss form to energy and
momentum Fourier coefficients, with both weights fixed at 20. The original exploratory
training source is retained in `exploratory_sources/xtrain.py`; completed fitting logs,
configuration and history are supplied in `fit_records`. Independent training into a
fresh directory uses `train_field_matching.py` and the original training corpus:

```
python train_field_matching.py --campaign /path/to/operator_consolidated_20261119 --output /new/fits --seed 0
```

The original A model remains the primary model, including the matched A/B/C experiment
and the independent query-cost confirmation. D20 is a separately developed extension.
This confirmation does not establish a new cost advantage for D20.
