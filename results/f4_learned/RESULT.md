# Result of block F4: TRIAGE (`tri_all`) against the learned defenses, and server cost

**Date:** 2026-11-25. Analysis by `scripts/f4_analysis.py` (hash c294e73c, unchanged since the freeze in `PREREGISTRATION.sha256`), output in `analysis/` (`results.txt`, `per_seed.csv`, `per_cell.csv`, `cost.csv`).

## Execution

- **Grid:** 3,040 of 3,040 jobs on vm3 (8 systems × 19 cells × seeds 62–71 × 2 datasets, step parity `@stmedian`), ended 2026-11-25 05:50 UTC. 40 jobs failed, all `gradf`/`fedstrategist` BloodMNIST `label_flipping`, the bug of Addendum 1. No infrastructure failures.
- **Addendum 1 rerun:** 60 of 60 jobs with the fixed pretraining, no failures (ended 09:10 UTC). The 20 outputs of those jobs that had completed with the buggy pretraining are kept in `superseded/` and are not analysed. The analysis reads the rerun outputs.
- **Cost:** 156 of 156 isolated runs, one at a time, after the grid (05:50–07:50 UTC).
- Every result was copied from vm3 to the PC on 2026-11-25. The SHA-256 of all 3,372 files under `raw/`, `cost/` and `superseded/` matches on both machines.

## Decision

- **R1 against the learned defenses holds.** L1 is significant and L2 holds.
- **R4 holds.** C1 holds on both datasets.

## Primary hypotheses

The best learned defense is `fedstrategist` on BloodMNIST and `adaaggrl` on MNIST.

| | difference (p.p.) | interval | seeds won | test |
|---|---|---|---|---|
| L1, BloodMNIST H = 250: `tri_all` − `fedstrategist` | +5.66 | CI95 [+4.50; +6.81] | 10/10 | Wilcoxon p = 0.0010, holds |
| L2, MNIST H = 150: `tri_all` − `adaaggrl` | +3.23 | CI90 [+2.28; +4.18] | — | non-inferiority (> −1) t p < 0.0001, holds |

The TOST p of L2 (0.999) only shows that the difference falls outside the ±1 p.p. band on the favorable side. It is not evidence against non-inferiority.

## Secondary family (BloodMNIST, H = 250, Holm over L3–L8)

| | difference (p.p.) | CI95 | seeds won | Holm p |
|---|---|---|---|---|
| L3 vs `gradf` | +6.21 | [+5.23; +7.18] | 10/10 | 0.0059 |
| L4 vs `fedstrategist` | +5.66 | [+4.50; +6.81] | 10/10 | 0.0059 |
| L5 vs `adaaggrl` | +6.95 | [+4.35; +9.55] | 9/10 | 0.0059 |
| L6 vs `tars` | +7.19 | [+6.15; +8.23] | 10/10 | 0.0059 |
| L7 vs `adabfl` | +15.33 | [+14.19; +16.48] | 10/10 | 0.0059 |
| L8 vs `fltrust` | +9.96 | [+6.86; +13.06] | 10/10 | 0.0059 |

All six hold. L8 repeats on F4's grid the F3 claim against FLTrust, with step parity on both sides and everything run on one machine.

## Descriptive

- **Best learned defense against `fltrust`.** On BloodMNIST, `fedstrategist` beats FLTrust at every horizon: H = 150 +5.26 [+1.67; +8.86], H = 250 +4.31 [+1.40; +7.21], H = 300 +4.88 [+0.87; +8.89]. On MNIST, `adaaggrl` − `fltrust` = −0.28 [−2.17; +1.61], with no difference shown.
- **Each learned defense against `random`** (`analysis/per_seed.csv`). `random` is GRADF with its selector replaced by a uniform draw among GRADF's 7 rules, so it keeps GRADF's hardening layers (magnitude bound, clipping and Laplace noise, accuracy-regression check on the root). It is a like-for-like reference only for `gradf`. `fedstrategist` uses the same 7 rules without the layers; `tars` chooses among 4 rules (Krum, Median, Trimmed Mean, FLTrust) without the layers; `adaaggrl` and `adabfl` weight clients instead of choosing a rule. For those four, the contrast mixes the learning with the layers and the action set. On BloodMNIST at H = 250 every learned defense is below `random`, each with its CI95 entirely below zero: `fedstrategist` −2.63 [−3.99; −1.26], `gradf` −3.17 [−4.35; −1.99], `adaaggrl` −3.92 [−6.61; −1.22], `tars` −4.16 [−5.57; −2.74], `adabfl` −12.30 [−13.45; −11.16]; the same holds at H = 150 and 300. On MNIST, `gradf` (−3.90), `tars` (−3.29), `adabfl` (−11.69) and `fedstrategist` (−0.90 [−1.64; −0.17]) are below `random`, and `adaaggrl` does not differ from it (−0.57 [−1.67; +0.53]). Mean accuracy at the primary horizon, BloodMNIST H = 250 / MNIST H = 150: `tri_all` 0.644 / 0.888, `random` 0.613 / 0.861, `fedstrategist` 0.587 / 0.852, `gradf` 0.582 / 0.822, `adaaggrl` 0.574 / 0.856, `tars` 0.572 / 0.828, `fltrust` 0.544 / 0.858, `adabfl` 0.490 / 0.744.
- **Each learned defense against `fltrust`.** On BloodMNIST at H = 250 only `fedstrategist` has a CI95 above zero (+4.31); `gradf` +3.76, `adaaggrl` +3.01 and `tars` +2.78 cross zero, and `adabfl` is below (−5.37). On MNIST none is above `fltrust`; `gradf` (−3.61), `tars` (−3.00) and `adabfl` (−11.40) are below.
- **MNIST, `tri_all` − `fltrust`:** +2.95, CI90 [+1.57; +4.33].
- **Other BloodMNIST horizons.** At H = 150, `tri_all` − `fedstrategist` = +6.27 and `tri_all` − `fltrust` = +11.53. At H = 300, `tri_all` − `fedstrategist` = +4.56 and `tri_all` − `fltrust` = +9.44.
- **Per cell against the best learned defense.** Wins, ties and losses are counted beyond 2 standard errors over seeds:

| dataset, horizon | wins | ties | losses |
|---|---|---|---|
| BloodMNIST H = 150 | 11 | 7 | 1 |
| BloodMNIST H = 250 | 9 | 8 | 2 |
| BloodMNIST H = 300 | 9 | 7 | 3 |
| MNIST H = 150 | 11 | 7 | 1 |

- **The losses.**
  - BloodMNIST: `fltrust_aligned` α 0.5 at every horizon (−4.0 to −6.6); `sign_flipping` α 0.5 at H = 250 (−3.1); `sign_flipping` α 0.05 at H = 300 (−15.0); `label_flipping` α 0.5 at H = 300 (−3.6).
  - MNIST: `fltrust_aligned` α 0.5 (−0.16).
  - The `sign_flipping` α 0.05 loss at H = 300 is the late breakage already described in D1 (`results/horizon500/RESULT.md`), which `tri_all_sc` removes (`results/tri_all_sc/RESULT.md`). It is a tie at H = 250.

## Cost (server seconds per round, median over rounds 6–30, isolated, 1 thread)

| system | BloodMNIST | MNIST |
|---|---|---|
| `tri_all` | 1.956 | 1.878 |
| `sr_bin` | 1.937 | 1.809 |
| `adaaggrl` | 2.432 | 2.291 |
| `gradf` | 0.189 | 0.217 |
| `fedstrategist` | 0.064 | 0.107 |
| `random` | 0.053 | 0.093 |
| `tars` | 0.042 | 0.086 |
| `flame` | 0.041 | 0.085 |
| `fltrust`, `fedavg`, `cos_bin`, `cosserver_only` | 0.039 | 0.083–0.084 |
| `adabfl` | 0.009 | 0.009 |

- **C1:** `adaaggrl` − `tri_all` median +0.479 s on BloodMNIST and +0.408 s on MNIST, one-sided Wilcoxon over 6 pairs p = 0.0156 on each. `tri_all` is faster on both datasets, so C1 holds.
- **C2:** `tri_all` / `fltrust` = 50.1× [46.3; 54.3] on BloodMNIST and 22.6× [21.7; 23.6] on MNIST. `tri_all` / `flame` = 48.0× [44.9; 51.3] and 22.2× [21.1; 23.3]. Almost all of `tri_all`'s cost is the inversion score: `sr_bin` alone costs 99% of it on BloodMNIST and 96% on MNIST. The logistic model is declared the best case for this overhead (A3).
- **Pretraining:** `gradf` 69 s and `fedstrategist` 68 s on BloodMNIST; 116 s and 117 s on MNIST.
