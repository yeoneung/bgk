| $N,\lambda,t$ | Ref. (s) | GPU (s) | Distribution | Density | Energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| $256,1,4$ | 0.393 | 0.0223 | 0.516 | 0.889 | 1.06 |
| $256,20,0.2$ | 0.385 | 0.0226 | 0.617 | 1.12 | 0.934 |
| $1024,1,4$ | 6.16 | 0.0725 | 1.03 | 0.902 | 1.00 |
| $1024,20,0.2$ | 6.15 | 0.0780 | 0.677 | 1.94 | 2.02 |
| $256,1,10$ | 0.978 | 0.169 | 0.557 | 1.55 | 1.20 |
| $256,20,10$ | 19.3 | 0.740 | 5.34 | 0.993 | 249 |

Table: \label{tab:cost} Cost and accuracy for A from its first training run. Reference uses sixteen paths on one CPU core; GPU uses 64 draws. Distribution, Density and Energy report continuation-bootstrap 95th percentiles of the three normalized error measures. Cost is compared at matched accuracy when all three are below one. The archive reports all draw counts, controls and timing repeats.
