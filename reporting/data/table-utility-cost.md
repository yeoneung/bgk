| Query / class | A | GC | Ref. (s) | GPU (s) | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| $1024,10,0.4$ / Fourier | 9/9 | 1/3 | 0.562 | 0.0718 | 7.80--7.86 |
| $1024,10,0.4$ / 3D checkerboard | 9/9 | 1/3 | 0.571 | 0.0721 | 7.84--7.94 |
| $1024,10,0.4$ / Temperature slabs | 0/9 | 0/3 | 0.569 | 0.0711 | -- |
| $256,5,10$ / Fourier | 5/9 | 0/3 | 0.441 | 0.237 | 1.87 |
| $256,5,10$ / 3D checkerboard | 5/9 | 0/3 | 0.439 | 0.235 | 1.84--1.87 |
| $256,5,10$ / Temperature slabs | 7/9 | 0/3 | 0.436 | 0.235 | 1.85--1.86 |

Table: \label{tab:utility-cost} Independent confirmation with the original final weights. A counts input--fit comparisons meeting all accuracy criteria, three inputs times three fits; GC counts three inputs. Each continuation-bootstrap 95th percentile must be below one for the distributional distance and density/energy MSE. Times are medians across the three inputs; reference uses sixteen paths and the fastest measured count of 1, 8 or 16 CPU workers for each input. GPU uses 64 clouds from the preselected first fit. Time-ratio ranges include only its inputs meeting all criteria; a dash means none. GPU and parallel-CPU settings have seven repetitions with randomized method order, single-thread CPU three. Transfers and physical-coefficient output are included; loading, compilation and pool creation are excluded.
