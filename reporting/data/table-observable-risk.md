| $N,\lambda,t$ | Predictor | $R$ | $\Delta_M$ MSE ratio | $\Delta_E$ MSE ratio |
| --- | ---: | ---: | ---: | ---: |
| $1024,10,0.4$ | A: first model | 64 | 0.474 (0.842) | 0.377 (0.784) |
| $1024,10,0.4$ | A: three models | 64 | 0.722 (1.09) | 0.393 (0.601) |
| $1024,10,0.4$ | A: three models | 16 | 1.31 (1.67) | 1.16 (1.54) |
| $1024,10,0.4$ | GC: exact moments | -- | 18.0 (19.6) | 6.22 (6.93) |
| $1024,10,0.4$ | Fixed moments | -- | 24.7 (26.8) | 7.87 (8.80) |
| $256,5,10$ | A: first model | 64 | 0.548 (1.01) | 1.02 (10.5) |
| $256,5,10$ | A: three models | 64 | 0.601 (1.04) | 1.42 (5.36) |
| $256,5,10$ | A: three models | 16 | 1.61 (2.19) | 4.50 (14.4) |
| $256,5,10$ | GC: exact moments | -- | 18.7 (20.7) | 2.00 (3.68) |
| $256,5,10$ | Fixed moments | -- | 19.3 (21.5) | 2.04 (3.75) |

Table: \label{tab:observable-risk} Primary bulk-velocity and secondary energy-fluctuation predictions on nine independent initial fields. Entries are MSE ratios averaged over inputs for $R$ generated clouds against sixteen reference continuations, with field-and-continuation resampling 95th percentiles in parentheses. Rows for three models report their mean MSE ratios. GC uses exact conditional moments at zero sampling cost; fixed moments give zero for both observables. A dash denotes a direct prediction without sampling.
