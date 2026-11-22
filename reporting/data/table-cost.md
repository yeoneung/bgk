| $N,\lambda,t$ | Ref. (s) | GPU (s) | Law upper | Density upper | Energy upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| $256,1,4$ | 0.393 | 0.0223 | 0.516 | 0.889 | 1.06 |
| $256,20,0.2$ | 0.385 | 0.0226 | 0.617 | 1.12 | 0.934 |
| $1024,1,4$ | 6.16 | 0.0725 | 1.03 | 0.902 | 1.00 |
| $1024,20,0.2$ | 6.15 | 0.0780 | 0.677 | 1.94 | 2.02 |
| $256,1,10$ | 0.978 | 0.169 | 0.557 | 1.55 | 1.20 |
| $256,20,10$ | 19.3 | 0.740 | 5.34 | 0.993 | 249 |

Table: \label{tab:cost} Preselected A fit-zero cost/precision queries. Reference uses sixteen paths on one CPU core; GPU uses 64 draws. The separate conditional upper diagnostics use the reference-variance/16 physical precision target and the feature-law allowance. All three are required for a precision-qualified comparison. Full CPU, draw-count, GC and raw repeat timings are supplied in the numerical archive.
