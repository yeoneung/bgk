| Stage | $N$ | $\lambda$ | Fields | Paths |
| --- | ---: | ---: | ---: | ---: |
| Training | 64,256,512 | 1,5,20 | $5\times8$ | 32 |
| Validation | 64,256,512 | 1,5,20 | $5\times1$ | 32 |
| Endpoint | 64,128,256,512,1024 | 1,10,20 | $6\times6$ | 64 |
| Large-count subset | 2048 | 10,20 | $2\times3$ | 64 |
| Composition | 256 | 1,5,20 | $3\times3$ | 64 |

Table: \label{tab:design} Fixed data design. Fields count continuous initial-field realizations; reusing a field across counts or rates does not add independent fields. The large-count subset resamples the first three Fourier and slabs test fields at the new count. Endpoint conditions average six inputs; composition and the large-count subset average three.
