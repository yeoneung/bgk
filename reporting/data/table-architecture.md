| Item | Setting |
| --- | ---: |
| Particle/shared state | 9 per particle / 4 per cloud |
| Hidden width / parameters | 192 / 329,101 in every arm |
| Activation / pooling | SiLU / arithmetic mean |
| Flow integrator | Heun: 12 steps for generation; 4 in decoded losses |
| Optimizer / decay | AdamW / $10^{-5}$ |
| Learning rate | $7\times10^{-4}$ to $10^{-4}$, cosine |
| Updates / batch | 60,000 / 4 conditions $\times$ 16 paths |
| Gradient clipping | Norm 5 |
| Loss weights | 0.2, 1, 5, 0.25 |
| Selection | Final prescribed checkpoint; 3 training runs per arm |

Table: \label{tab:architecture} Common architecture and fitting settings. Only the predefined position representation or velocity-moment decoder changes between arms. Monitoring at updates 10,000, 30,000 and 60,000 does not select checkpoints.
