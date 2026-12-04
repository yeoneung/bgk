| $N,\lambda,t$ | Predictor | $W_M$ MSE ratio | $W_E$ MSE ratio |
| --- | ---: | ---: | ---: |
| $1024,10,0.4$ | A: first fit | 0.474 (0.842) | 0.377 (0.784) |
| $1024,10,0.4$ | A: three fits | 0.722 (1.09) | 0.393 (0.601) |
| $1024,10,0.4$ | GC: exact moments | 18.0 (19.6) | 6.22 (6.93) |
| $1024,10,0.4$ | Fixed moments | 24.7 (26.8) | 7.87 (8.80) |
| $256,5,10$ | A: first fit | 0.548 (1.01) | 1.02 (10.5) |
| $256,5,10$ | A: three fits | 0.601 (1.04) | 1.42 (5.36) |
| $256,5,10$ | GC: exact moments | 18.7 (20.7) | 2.00 (3.68) |
| $256,5,10$ | Fixed moments | 19.3 (21.5) | 2.04 (3.75) |

Table: \label{tab:observable-risk} Prediction of physical collective fluctuations on nine independent initial fields. Each entry is the mean inputwise MSE ratio to sixteen reference paths, with its field-and-continuation resampling 95th percentile in parentheses. A uses 64 generated clouds; three-fit rows average separately deployed models. GC uses exact conditional moments at zero sampling cost. Fixed moments give zero drift. All draws, controls, individual fields and budget sensitivities are retained in the archive.
