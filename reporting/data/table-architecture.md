| Item | Setting |
| --- | ---: |
| Particle/shared state | 9 per particle / 4 per cloud |
| Hidden width / parameters | 192 / 329,101 in every model |
| Activation / pooling | SiLU / arithmetic mean |
| Flow integrator | Heun: 12 steps for generation; 4 in decoded losses |
| Optimizer / decay | AdamW / $10^{-5}$ |
| Learning rate | $7\times10^{-4}$ to $10^{-4}$, cosine |
| Updates / batch | 60,000 / 4 conditions $\times$ 16 continuations |
| Gradient clipping | Norm 5 |
| Loss weights | 0.2, 1, 5, 0.25 |
| Selection | Final checkpoint; 3 training runs per model |

Table: \label{tab:architecture} Architecture and training settings for the A/B/C comparison. Only the position representation or moment decoder changes between these models.
