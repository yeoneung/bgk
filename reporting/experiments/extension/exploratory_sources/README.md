# Exploratory search for stronger results (Claude, 2026-12-04)

Purpose: look for results that make the operator paper more persuasive while keeping its
backbone (same network, latent state, sampler, metrics and sealed campaign).
Everything here is **exploratory and post hoc**. Nothing in the sealed campaign
`operator_consolidated_20261119`, in `CMAME_SUBMISSION` or in `mathcom_submission_v2`
was modified; the sealed folder is only read. A result from this folder may enter the
paper only as a labelled post hoc extension, or after a pre-registered confirmation run.

## Layout

- `src/` byte-identical copies of the sealed scientific sources (SHA-256 checked).
- `xtrain.py` the sealed training loop with options. With default options it reproduces the
  sealed fit `A_seed0` bit for bit (loss at updates 1,000 and 2,000 identical to 15 digits).
- `xeval.py` the sealed sampler, seeds and metrics for any checkpoint. Re-scoring the sealed
  `A_seed0` on the N=2048 set reproduces the archived scores exactly (max difference 0.0).
- `xcanon.py` moment-anchored composition (inference only, no retraining).
- `gen_data.py` new data with the sealed generator and reference simulator.
- Bulk data: `C:\Users\YE\bgk_explore_data_20261204` (outside Dropbox, regenerable from seeds).

## Variants (fit seed 0 unless stated; same initialization, batch stream and Gaussian stream as sealed A_seed0)

| name | change relative to the sealed arm A |
| --- | --- |
| `D5`, `D20` | mean-matching U-statistic (already used for the density Fourier coefficients) also applied to the kinetic-energy and momentum Fourier coefficients, weight 5 or 20 |
| `S` | symmetry augmentation of the training cells: (v, t, rate) -> (a v + c, t / a, a rate), a log-uniform in [0.4, 2.5], c ~ N(0, 0.5^2 I) |
| `D20_bigN` | D20 with training sizes 64, 256, 512 plus 2048 (same 40 training fields; two training cells per batch at N = 2048) |
| `data4` | 160 training fields instead of 40 (data generated, fit NOT run) |
| anchored composition | inference only: every call of a rollout is evaluated in the Galilean frame and velocity units of the initial cloud |

Fits completed: D5, D20 (seeds 0, 1, 2), D80, S, D20_bigN (seed 0 unless stated). All runs finished on 2026-12-04 at 20:20;
the report is built by `build_report_final.py` from `results/report-numbers.json` and `results/amplitude-retained.json`.

Data sets created here: `train_data4`, `train_bigN`, `confirm` (fresh fields, N = 256..4096),
`confirm_long` (fresh long-horizon inputs, t = 1, 2, 5, 10), `confirm_long40` (t = 10, 20, 40).

Results and the full list of runs, including the ones that did not help, are in `results/` and in
the report `review_20261114/BGK_exploration_results_20261204.docx`.
