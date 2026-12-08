# Result: E1 option 1 development (frozen ResNet-18 features + federated logistic head)

Analyzed 2026-11-23 against `PLAN.md` (frozen before the runs). 246/246 jobs, no failures. Full tables: `analysis.md` (`scripts/analyze_e1_features.py`), `signal_auc.csv` / `signal_auc.txt` (`scripts/signal_auc.py`).

## Verdict: NO-GO

| Criterion (BloodMNIST features, H = 250, seeds 115–117) | Value | |
|---|---|---|
| 1. no-attack ceiling above pixel ceiling | 0.794 vs 0.688 | pass |
| 2. mean `tri_all` − `cos_bin` over 19 cells × 3 seeds ≥ 0 | −0.029 (per seed −0.011, −0.041, −0.037) | **fail** |

The difference is negative at every horizon from 100 to 300 rounds. CIFAR-10 (descriptive): ceiling 0.839; `tri_all` − `cos_bin` = −0.012 at H = 250.

By the plan, the conference paper is written without the feature setting and no confirmation runs.

## What drives it

`tri_all` beats `cos_bin` in 12/19 cells on BloodMNIST and 13/19 on CIFAR-10 (largest gain: FLTrust-aligned, +0.16 / +0.17). The mean is negative because of systematic collapses:

| Cell | `tri_all` | `cos_bin` | AUC of S_R |
|---|---|---|---|
| Blood, sign flipping, α = 0.1 | 0.24 (3/3 seeds) | 0.66 | 0.27 |
| Blood, trim, α = 0.05 | 0.12 (2/3 seeds) | 0.74 | 0.36 |
| Blood, label flipping, α = 0.1 | 0.50 (3/3 seeds) | 0.63 | 0.29 |
| CIFAR, sign flipping, α = 0.05 / 0.1 | 0.48 / 0.46 (3/3) | 0.76 / 0.80 | 0.40 / 0.27 |

On features the inversion score is *inverted* (AUC < 0.5) for sign and label flipping, while it was informative on pixels. Under the AND rule, an inverted S_R rarely flags the Byzantine clients, so they are aggregated. The signal requirement of S_R is representation-dependent (an M9 finding).

## Cost (PC, 16 processes)

Mean job time: `tri_all` 50 min (Blood) / 55 min (CIFAR), server 9.5 s per round; `cos_bin` 2 / 10 min; ceiling 1.3 / 6 min.
