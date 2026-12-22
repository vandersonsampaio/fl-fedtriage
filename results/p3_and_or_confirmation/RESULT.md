# Result of the confirmation of the AND − OR memory interaction (campaign C of P3)

**Date:** 2026-12-20. Confirmatory, as declared in [`PREREGISTRATION.md`](PREREGISTRATION.md) (frozen 2026-12-07, before any run on the confirmation seeds). After the last job, the hashes in `PREREGISTRATION.sha256` and `CODE.sha256` were verified unchanged on the PC, where the analysis ran. Analysis by `scripts/p3_and_or_analysis.py`, output in `analysis/` (`results.txt`, `per_seed.csv`, `per_cell.csv`, `mechanisms.csv`).

## Execution

- **Grid:** 2,280 of 2,280 jobs (`tri_all`, `tri_all_lam1`, `tri_any`, `tri_any_lam1` × 19 cells × 10 seeds on BloodMNIST, 93–102, and 20 on MNIST, 93–112), all with `--instrument`, on the VM in the container `triage-c`, 6 jobs in parallel with one thread each. The queue ran in one session from 2026-12-07 16:39 to 2026-12-20 07:02 UTC (about 302 h). No job failed and none needed a rerun.
- **Code:** the queue checked `CODE.sha256` at its start.
- **Transfer:** the 6,840 raw files on the PC have the same SHA-256 as those on the VM.
- **Missing values:** none; every seed has a finite primary value in every arm and cell, so no seed was dropped.

## Primary tests

I = (`tri_all` λ 2 − λ 1) − (`tri_any` λ 2 − λ 1), per cell and seed in p.p., mean over the 19 cells per seed; one-sided Wilcoxon signed-rank (H1: I > 0), exact distribution (no ties or zeros), Holm over the two datasets at α = 0.05.

| dataset, horizon | seeds | mean I (p.p.) | CI95 | one-sided 95% lower bound | seeds > 0 | p | Holm p | confirmed |
|---|---|---|---|---|---|---|---|---|
| BloodMNIST H = 250 | 10 | **+7.86** | [+6.15; +9.56] | +6.48 | 10/10 | 9.8 × 10⁻⁴ | 9.8 × 10⁻⁴ | **yes** |
| MNIST H = 150 | 20 | **+3.26** | [+2.67; +3.85] | +2.78 | 20/20 | 9.5 × 10⁻⁷ | 1.9 × 10⁻⁶ | **yes** |

Per-seed I, in seed order: BloodMNIST H = 250 +10.29, +10.61, +9.98, +8.93, +4.08, +7.68, +9.53, +5.02, +5.40, +7.04; MNIST H = 150 +3.12, +4.23, +3.31, +1.38, +2.69, +4.81, +4.09, +3.42, +4.52, +1.98, +1.77, +4.66, +1.39, +3.55, +2.66, +2.83, +1.83, +3.07, +6.14, +3.83.

By the reading rule, H1 is **confirmed on both datasets**, with every seed positive and each p the smallest attainable for its number of seeds. The means are close to the exploratory ones from seeds 62–71 ([`results/p3_mechanisms/RESULT.md`](../p3_mechanisms/RESULT.md): BloodMNIST +7.96, MNIST +3.59).

## Secondary (descriptive)

### The 2 × 2 and the simple memory effects

| dataset, horizon | AND λ 2 | AND λ 1 | OR λ 2 | OR λ 1 | memory in AND | memory in OR | I (CI95, seeds > 0) |
|---|---|---|---|---|---|---|---|
| BloodMNIST H = 250 (primary) | 0.6474 | 0.6074 | 0.5648 | 0.6034 | +4.00 | −3.86 | +7.86 [+6.15; +9.56], 10/10 |
| BloodMNIST H = 150 | 0.6273 | 0.5840 | 0.5557 | 0.5713 | +4.33 | −1.55 | +5.88 [+3.50; +8.27], 10/10 |
| MNIST H = 150 (primary) | 0.8832 | 0.8586 | 0.8717 | 0.8798 | +2.46 | −0.81 | +3.26 [+2.67; +3.85], 20/20 |

- **The memory has opposite signs under the two rules.** At the primary horizons it helps the AND on every seed of both datasets, and hurts the OR on 10/10 BloodMNIST seeds (CI95 [−5.35; −2.36]) and 16/20 MNIST seeds ([−1.34; −0.27]).
- **The ranking of the rules depends on the memory.** Without it, AND − OR is +0.40 [−0.71; +1.51] on BloodMNIST and −2.12 [−2.58; −1.65] on MNIST, where the OR is better on 20/20 seeds. With it, AND − OR is +8.26 [+6.46; +10.05] and +1.15 [+0.70; +1.60].

### Per cell (interaction beyond 2 standard errors over seeds)

| dataset, horizon | AND gains more | tie | OR gains more |
|---|---|---|---|
| BloodMNIST H = 150 | 6 | 13 | 0 |
| BloodMNIST H = 250 | 9 | 10 | 0 |
| MNIST H = 150 | 12 | 7 | 0 |

- **BloodMNIST H = 250:** `gaussian_noise` at all three α (α 0.05 +29.1, α 0.5 +26.0, α 0.1 +14.5), `label_flipping` α 0.1 (+15.3), `trim_attack` α 0.1 (+10.6), `sign_flipping` α 0.1 (+10.1) and α 0.5 (+9.3), `low_mag_backdoor` α 0.5 (+9.4) and α 0.05 (+8.4).
- **MNIST H = 150:** `gaussian_noise` at all three α (α 0.5 +8.6, α 0.05 +7.8, α 0.1 +7.4), `label_flipping` α 0.1 (+7.9), `sign_flipping` α 0.05 (+6.6) and α 0.1 (+3.8), `trim_attack` α 0.05 (+6.1) and α 0.5 (+2.4), `low_mag_backdoor` α 0.1 (+4.9) and α 0.05 (+2.9), `krum_collusion` α 0.1 (+1.5) and α 0.5 (+0.7).

### Sensitivity to the attack family and to α (not preregistered)

These breakdowns were computed after the primary result was known, at the primary horizons. The CIs are t over seeds.

| subset | BloodMNIST I | seeds > 0 | MNIST I | seeds > 0 |
|---|---|---|---|---|
| all 19 cells | +7.86 [+6.15; +9.56] | 10/10 | +3.26 [+2.67; +3.85] | 20/20 |
| without `gaussian_noise` | +4.98 [+3.55; +6.41] | 10/10 | +2.39 [+1.89; +2.89] | 20/20 |
| α 0.05 | +8.32 [+5.53; +11.10] | 10/10 | +3.59 [+2.13; +5.05] | 17/20 |
| α 0.1 | +8.71 [+5.65; +11.77] | 10/10 | +4.65 [+3.46; +5.83] | 20/20 |
| α 0.5 | +6.73 [+4.81; +8.65] | 10/10 | +1.80 [+1.35; +2.25] | 20/20 |

- `gaussian_noise`, 3 of the 19 cells, carries 47% of the summed interaction on BloodMNIST and 38% on MNIST. Removing any other single family leaves at least +7.99 and +3.20. With any one family removed, the mean stays positive on every seed of both datasets.
- Without `gaussian_noise`, the memory effect in the AND falls to +0.87 [+0.02; +1.72] on BloodMNIST and +1.36 [+1.12; +1.61] on MNIST, while in the OR it stays at −4.11 [−5.33; −2.89] and −1.03 [−1.54; −0.52]. On BloodMNIST, the interaction outside `gaussian_noise` is therefore mostly the loss of the OR, not a gain of the AND.

### Instrumented logs (means over cells, seeds and rounds up to the primary horizon; not causal)

| dataset | arm | ESS_H | P_B | S_B | honest excluded | Byzantine admitted | fallback |
|---|---|---|---|---|---|---|---|
| BloodMNIST | AND λ 2 | 7.35 | 0.088 | 0.192 | 0.071 | 0.542 | 0 |
| | AND λ 1 | 7.23 | 0.123 | 0.335 | 0.096 | 0.527 | 0 |
| | OR λ 2 | 2.96 | 0.099 | 0.100 | 0.511 | 0.162 | 0.007 |
| | OR λ 1 | 4.03 | 0.077 | 0.084 | 0.504 | 0.150 | 0.004 |
| MNIST | AND λ 2 | 7.20 | 0.084 | 0.209 | 0.093 | 0.477 | 0 |
| | AND λ 1 | 7.23 | 0.108 | 0.277 | 0.096 | 0.454 | 0 |
| | OR λ 2 | 3.06 | 0.063 | 0.068 | 0.532 | 0.136 | 0.036 |
| | OR λ 1 | 4.16 | 0.078 | 0.096 | 0.530 | 0.122 | 0.029 |

- **AND:** the memory lowers the Byzantine weight mass P_B and the bounded Byzantine share S_B on both datasets, and changes the honest effective sample size ESS_H little (+0.12 and −0.03).
- **OR:** the memory lowers ESS_H by about 1.1 clients on both datasets (−1.07 and −1.11) with almost the same honest exclusion, so it concentrates the weight among the honest clients that remain. Its effect on the Byzantine side differs by dataset: P_B and S_B rise on BloodMNIST (+0.021 and +0.017) and fall on MNIST (−0.015 and −0.028), although the OR loses accuracy on both.
- The AND admits more than three times as many Byzantine updates as the OR and excludes far fewer honest ones (0.07–0.10 against 0.50–0.53). Its S_B is higher than the OR's at both λ, so a smaller Byzantine share does not by itself go with higher accuracy here.
- ESS_H is undefined, and left out, in 0.9–2.9% of the OR rounds and in none of the AND rounds.

## Reading and caveats

- The confirmatory claim is the interaction, on each dataset: on unused seeds, the memory helps the AND more than the OR of the same two signals. The simple effects, the ranking of the rules and the mechanisms are descriptive.
- The contrast keeps the signals and thresholds fixed, which the AND − cosine contrast of campaign B ([`results/p3_confirmation/RESULT.md`](../p3_confirmation/RESULT.md), confirmed on BloodMNIST only) does not. It supports a dependence on the combination rule for these two signals, this model and these attacks, not a claim about agreement rules in general.
- The effect is uneven: 10 of 19 cells on BloodMNIST and 7 of 19 on MNIST are ties, and `gaussian_noise` is the largest contributor on both.
- The instrumented measures are associations between aggregated trajectories; they do not establish why the OR loses accuracy with memory.
- No outcome changes the frozen configuration of `tri_all`, and no other campaign is run on these seeds.
