# Result of signal combination × memory on the F3 grid (campaign A of P3)

**Date:** 2026-12-06. Exploratory, as declared in [`ADDENDUM.md`](ADDENDUM.md) (frozen 2026-11-28 00:25:09 -0300). The 15 hashes in `ADDENDUM.sha256` were verified unchanged after the last job. Analysis by `scripts/p3_mechanisms_analysis.py`, output in `analysis/` (`results.txt`, `per_seed.csv`, `per_cell.csv`); instrumented-log summary by `scripts/p3_mechanism_logs.py`, output in `analysis/mechanism_{cells,overall}.csv`. Outside every Holm family of F3, F4 and of the P3 confirmation; no multiplicity correction; the frozen configuration of `tri_all` does not change.

## Execution

- **Grid:** 1,140 of 1,140 jobs (`sr_bin_lam1`, `tri_any`, `tri_any_lam1` × 19 cells × seeds 62–71 × 2 datasets), with `--instrument`, run after the confirmation in the P3 queue (`results/p3_queue/`), on the PC, 8 jobs in parallel with `OMP_NUM_THREADS=2` each, from 2026-12-01 to 2026-12-06 10:55 in daytime sessions, drained between sessions and resumed from checkpoints. All of it ran on `cbdef252` with a clean tree. No job failed.
- **Pairing:** the five other arms come from `results/f3_confirmation` (`cos_bin`, `sr_bin`, `tri_all`), `results/f3_cos_lam1` (`cos_bin_lam1`) and `results/f3_lam1` (`tri_all_lam1`). The reproduction test run before the freeze (`repro/repro_check.txt`) matched them bit for bit over 40 rounds.
- **Seed use:** the fifth use of seeds 62–71, a declared deviation (see the addendum). Nothing below is confirmatory.

## Arm means (accuracy, mean over cells and seeds)

| dataset, horizon | `cos` λ 2 | `cos` λ 1 | `sr` λ 2 | `sr` λ 1 | AND λ 2 (`tri_all`) | AND λ 1 | OR λ 2 | OR λ 1 |
|---|---|---|---|---|---|---|---|---|
| BloodMNIST H = 250 (primary) | 0.6131 | 0.5913 | 0.5579 | 0.5485 | **0.6467** | 0.6038 | 0.5695 | 0.6061 |
| BloodMNIST H = 150 | 0.5746 | 0.5707 | 0.5512 | 0.5541 | **0.6292** | 0.5820 | 0.5393 | 0.5801 |
| BloodMNIST H = 300 | 0.6090 | 0.5898 | 0.5640 | 0.5584 | **0.6463** | 0.6015 | 0.5795 | 0.6036 |
| MNIST H = 150 (primary) | 0.8761 | 0.8615 | 0.8534 | 0.8584 | **0.8853** | 0.8557 | 0.8707 | 0.8770 |

AND with memory (`tri_all`) is the best of the eight arms at every horizon on both datasets. Without memory, the four rules are within about 1–2 p.p. of each other except `sr`, which trails on BloodMNIST.

## Contrasts at the primary horizons

Per cell and seed in p.p., mean over the 19 cells per seed, 10 pairs; two-sided Wilcoxon (smallest attainable p = 0.002) and t CI95, uncorrected. The full tables, including H = 150 and H = 300 on BloodMNIST, are in `analysis/results.txt`.

### Rules at fixed λ

| contrast | BloodMNIST H = 250 | p | MNIST H = 150 | p |
|---|---|---|---|---|
| AND − OR, λ 2 | **+7.72** [+6.92; +8.53] | 0.002 | **+1.46** [+0.62; +2.30] | 0.002 |
| AND − OR, λ 1 | −0.23 [−1.69; +1.23] | 0.85 | −2.14 [−2.89; −1.38] | 0.002 |
| `cos` − AND, λ 2 | −3.36 [−4.17; −2.55] | 0.002 | −0.92 [−1.23; −0.60] | 0.002 |
| `sr` − AND, λ 2 | −8.88 [−9.67; −8.10] | 0.002 | −3.18 [−3.62; −2.75] | 0.002 |
| `cos` − OR, λ 2 | +4.36 [+3.22; +5.50] | 0.002 | +0.54 [−0.25; +1.34] | 0.32 |
| `sr` − OR, λ 2 | −1.16 [−2.09; −0.23] | 0.014 | −1.72 [−2.49; −0.96] | 0.002 |
| `cos` − `sr`, λ 2 | +5.52 [+4.14; +6.90] | 0.002 | +2.27 [+1.81; +2.72] | 0.002 |
| `cos` − AND, λ 1 | −1.25 [−2.35; −0.14] | 0.037 | +0.58 [−0.11; +1.28] | 0.084 |
| `cos` − OR, λ 1 | −1.48 [−2.34; −0.62] | 0.010 | −1.55 [−2.38; −0.72] | 0.004 |
| `sr` − AND, λ 1 | −5.52 [−6.57; −4.48] | 0.002 | +0.27 [−0.20; +0.74] | 0.32 |
| `sr` − OR, λ 1 | −5.76 [−7.40; −4.11] | 0.002 | −1.86 [−2.41; −1.32] | 0.002 |
| `cos` − `sr`, λ 1 | +4.28 [+2.86; +5.70] | 0.002 | +0.31 [−0.49; +1.11] | 0.23 |

### Memory effect of each rule, A(rule, λ 2) − A(rule, λ 1)

| rule | BloodMNIST H = 250 | p | MNIST H = 150 | p |
|---|---|---|---|---|
| AND (`tri_all`) | **+4.29** [+3.87; +4.72], 10/10 | 0.002 | **+2.96** [+2.41; +3.50], 10/10 | 0.002 |
| `cos` | +2.18 [+1.24; +3.12], 9/10 | 0.004 | +1.46 [+0.54; +2.37], 10/10 | 0.002 |
| `sr` | +0.94 [−0.14; +2.01], 7/10 | 0.084 | −0.50 [−0.87; −0.12], 2/10 | 0.020 |
| OR | **−3.66** [−5.32; −2.00], 1/10 | 0.004 | −0.64 [−1.39; +0.11], 3/10 | 0.13 |

### Differences of memory effects

| contrast | BloodMNIST H = 250 | p | MNIST H = 150 | p |
|---|---|---|---|---|
| memory AND − memory OR | +7.96 [+6.56; +9.35] | 0.002 | +3.59 [+2.44; +4.75] | 0.002 |
| memory AND − memory `sr` | +3.36 [+2.21; +4.50] | 0.002 | +3.45 [+2.91; +3.99] | 0.002 |
| memory AND − memory `cos` | +2.12 [+1.07; +3.16] | 0.002 | +1.50 [+0.55; +2.45] | 0.010 |
| memory `cos` − memory OR | +5.84 [+4.27; +7.41] | 0.002 | +2.09 [+1.16; +3.03] | 0.006 |
| memory `sr` − memory OR | +4.60 [+3.02; +6.18] | 0.002 | +0.14 [−0.70; +0.98] | 0.77 |
| memory `cos` − memory `sr` | +1.24 [−0.25; +2.74] | 0.13 | +1.95 [+0.97; +2.94] | 0.002 |

(The signs are flipped from `results.txt` where needed so that AND comes first; "memory AND − memory `cos`" repeats the `f3_cos_lam1` interaction on the same seeds.)

The memory effects rank the same way on both datasets: AND > `cos` > `sr` > OR on BloodMNIST, AND > `cos` > `sr` ≈ OR on MNIST. **The memory helps AND the most and `cos` about half as much; it does not help `sr` and hurts OR.** The advantage of AND over OR is entirely a memory effect: without memory AND ties OR on BloodMNIST and loses to it on MNIST.

## Per cell (descriptive, beyond 2 standard errors over seeds)

Counts of cells +/0/− for every contrast and horizon are in `analysis/results.txt`; the main patterns at the primary horizons:

- **AND − OR, λ 2:** 13 cells favor AND on BloodMNIST H = 250 and none favor OR; on MNIST 8 favor AND and 2 favor OR. Without memory the counts are balanced (5/9/5 on BloodMNIST, 5/6/8 on MNIST). The largest differences in favor of OR are under `gaussian_noise` (−6.6 to −16.6 on both datasets) and `trim_attack` (α 0.1 on BloodMNIST, α 0.05 on MNIST, about −9); the largest in favor of AND are under `low_mag_backdoor` α 0.05 and `krum_collusion` α 0.05 (+9.4 and +11.2 on BloodMNIST, +4.1 and +3.8 on MNIST).
- **Memory in OR:** 7 cells negative on BloodMNIST H = 250, none positive. The largest losses are under `low_mag_backdoor` α 0.05 and α 0.1 (−14.3, −12.1), `sign_flipping` α 0.5 (−9.2), `label_flipping` α 0.05 and α 0.1 (−9.2, −6.4) and `sign_flipping` α 0.1 (−5.6). On MNIST, `low_mag_backdoor` α 0.1 and α 0.05 (−5.8, −4.6) and `label_flipping` α 0.1 (−3.1) go the same way, and `label_flipping` α 0.05 goes the other (+4.9).
- **Memory in AND:** no cell negative on either dataset at the primary horizons (9 positive on BloodMNIST H = 250, 11 on MNIST). The gains come from `gaussian_noise` (+13.9 to +24.6 on BloodMNIST, +8.9 to +10.8 on MNIST), `trim_attack` at α 0.05 and α 0.1 on BloodMNIST and α 0.05 on MNIST (+3.9 to +9.6) and `sign_flipping` α 0.05 on MNIST (+8.8).
- **Memory in `sr`:** mixed: large gains under `trim_attack` α 0.05 and α 0.1 (+13.0 and +13.5 on BloodMNIST, +7.8 and +6.7 on MNIST) and `sign_flipping` α 0.05 on MNIST (+11.8), large losses under `label_flipping` on MNIST (−7.8 to −11.8) and `sign_flipping` on BloodMNIST (−5.7, −5.8).

## Instrumented logs of the new arms (means over cells, seeds and all rounds; descriptive)

| dataset | arm | honest excluded | Byzantine admitted | Byzantine weight mass | Byzantine share of the update norm | Byzantine group without weight | fallback |
|---|---|---|---|---|---|---|---|
| BloodMNIST | `sr_bin_lam1` | 0.213 | 0.430 | 0.145 | 0.62 | 0.46 | 0 |
| | `tri_any` (OR λ 2) | 0.509 | 0.158 | 0.098 | 0.11 | 0.82 | 0.008 |
| | `tri_any_lam1` (OR λ 1) | 0.501 | 0.150 | 0.077 | 0.10 | 0.79 | 0.004 |
| MNIST | `sr_bin_lam1` | 0.209 | 0.318 | 0.096 | 0.38 | 0.57 | 0 |
| | `tri_any` (OR λ 2) | 0.529 | 0.137 | 0.062 | 0.07 | 0.81 | 0.032 |
| | `tri_any_lam1` (OR λ 1) | 0.524 | 0.123 | 0.077 | 0.11 | 0.80 | 0.027 |

- The OR rule excludes about half of the honest clients in every round (0.50–0.53), against 0.07–0.09 for AND and 0.42–0.44 for `cos` (from the confirmation logs on seeds 83–92, a different seed set, so only a rough comparison), and admits few Byzantine updates (0.12–0.16).
- Under OR, the Byzantine weight mass is already about zero without memory in most cells (`gaussian_noise`, `trim_attack`, `krum_collusion`, `sign_flipping` α 0.1). The cells where the memory hurts OR the most (`low_mag_backdoor`, `label_flipping`) are not cells where it raises the Byzantine mass: under `low_mag_backdoor` α 0.05 on BloodMNIST the mass is 0.20 with memory and 0.21 without, for a loss of 14.3 p.p.
- The one cell where the memory clearly raises the Byzantine mass under OR is `fltrust_aligned` α 0.5 (BloodMNIST 0.47 → 0.90, fallback 0.026 → 0.091), the same failure seen in `cos_bin`.
- `sr_bin_lam1` admits the most Byzantine updates of the new arms (0.43 on BloodMNIST), which make up most of the update norm (0.62), and the Byzantine contribution points away from the root direction (mean cosine −0.24).

## Reading and caveats

- The new arms show that the memory is not good for every rule: it helps AND the most, `cos` less, `sr` not at all, and it hurts OR. The AND–OR pair, which differs only in how the same two flags combine, is the clearest case: AND excludes few honest clients and admits many Byzantine ones, so the memory has Byzantine weight to remove; OR already blocks most Byzantine updates, so there is little left for it to remove. Honest exclusion alone does not order the rules (`cos` excludes more honest clients than `sr` and gains more from the memory). The frozen TRIAGE choice (AND with memory) is the best of the eight arms on both datasets, and its edge over the more exclusive OR depends on the memory.
- A possible mechanism for the loss under OR: with about half of the honest clients excluded each round, the counters h build up on honest clients too, so the memory down-weights part of the honest population for a long time. The logs fit this (the loss is large where the Byzantine mass does not change), but they do not show it directly: the summaries have no measure of how the weight is spread among honest clients. This is a hypothesis to test, not a finding.
- The mechanistic measures exist only for the three new arms here and the four arms of the confirmation, on different seeds; the comparisons across those sets are descriptive.
- Every result here is exploratory and uncorrected, on seeds used for the fifth time. The confirmatory claim of P3 is the one in [`results/p3_confirmation/RESULT.md`](../p3_confirmation/RESULT.md).
