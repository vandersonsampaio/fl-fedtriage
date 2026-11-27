# Result of the memory × rule interaction on the F3 grid (`cos_bin` with λ = 1)

**Date:** 2026-11-26. Exploratory, as declared in [`ADDENDUM.md`](ADDENDUM.md) (frozen 2026-11-26 20:09 -0300, hashes in `ADDENDUM.sha256`, all verified unchanged after the grid). Analysis by `scripts/f3_cos_lam1_analysis.py`, output in `analysis/` (`results.txt`, `per_seed.csv`, `per_cell.csv`). Outside every Holm family of F3 and F4; the frozen configuration of `tri_all` does not change. As declared, the ablation campaign on seeds 62–71 ends here.

## Execution

- **Grid:** 380 of 380 jobs (`cos_bin_lam1` × 19 cells × seeds 62–71 × 2 datasets), on the PC, 7 jobs in parallel with `OMP_NUM_THREADS=2` each (the F3 environment), from 2026-11-26 20:09 to 23:32. No job failed and there were no interruptions.
- **Pairing:** before the freeze, six F3 `cos_bin` jobs, including `fltrust_aligned` α 0.5 on both datasets, were rerun with the current code and matched F3 bit for bit over 40 rounds (`repro/repro_check.txt`). The other three arms come from `results/f3_confirmation` (`tri_all`, `cos_bin`) and `results/f3_lam1` (`tri_all_lam1`).

## The 2 × 2 (mean accuracy over cells and seeds)

| dataset, horizon | `tri_all` λ = 2 | `tri_all` λ = 1 | `cos_bin` λ = 2 | `cos_bin` λ = 1 |
|---|---|---|---|---|
| BloodMNIST H = 250 (primary) | 0.6467 | 0.6038 | 0.6131 | 0.5913 |
| BloodMNIST H = 150 | 0.6292 | 0.5820 | 0.5746 | 0.5707 |
| BloodMNIST H = 300 | 0.6463 | 0.6015 | 0.6090 | 0.5898 |
| MNIST H = 150 (primary) | 0.8853 | 0.8557 | 0.8761 | 0.8615 |

## Interaction and simple effects

Interaction = (`tri_all` λ 2 − λ 1) − (`cos_bin` λ 2 − λ 1), mean over the 19 cells per seed, 10 pairs; two-sided Wilcoxon (smallest attainable p = 0.002). Positive = the memory helps `tri_all` more than `cos_bin`.

| dataset, horizon | contrast | mean (p.p.) | CI95 | seeds > 0 | p |
|---|---|---|---|---|---|
| BloodMNIST H = 250 (primary) | **interaction** | **+2.12** | [+1.07; +3.16] | 10/10 | 0.002 |
| | memory in `tri_all` | +4.29 | [+3.87; +4.72] | 10/10 | 0.002 |
| | memory in `cos_bin` | +2.18 | [+1.24; +3.12] | 9/10 | 0.004 |
| BloodMNIST H = 150 | interaction | +4.33 | [+2.09; +6.56] | 9/10 | 0.004 |
| | memory in `tri_all` | +4.72 | [+4.16; +5.27] | 10/10 | 0.002 |
| | memory in `cos_bin` | +0.39 | [−1.48; +2.26] | 7/10 | 0.375 |
| BloodMNIST H = 300 | interaction | +2.55 | [+1.56; +3.55] | 10/10 | 0.002 |
| | memory in `tri_all` | +4.48 | [+4.10; +4.85] | 10/10 | 0.002 |
| | memory in `cos_bin` | +1.92 | [+1.00; +2.85] | 9/10 | 0.006 |
| MNIST H = 150 (primary) | **interaction** | **+1.50** | [+0.55; +2.45] | 9/10 | 0.010 |
| | memory in `tri_all` | +2.96 | [+2.41; +3.50] | 10/10 | 0.002 |
| | memory in `cos_bin` | +1.46 | [+0.54; +2.37] | 10/10 | 0.002 |

By the reading rule of the addendum, the primary interaction is positive and significant on both datasets: the memory helps more when S_R enters through the AND. The simple effects show how: the memory helps both rules, and helps `tri_all` about twice as much (the interaction is not driven by the memory hurting `cos_bin`).

## Sensitivity without `fltrust_aligned` α 0.5 (descriptive)

| dataset, horizon | interaction | CI95 | memory in `tri_all` | memory in `cos_bin` |
|---|---|---|---|---|
| BloodMNIST H = 250 | +2.04 | [+0.99; +3.08] | +4.62 | +2.58 |
| BloodMNIST H = 150 | +4.41 | [+2.22; +6.61] | +5.11 | +0.70 |
| BloodMNIST H = 300 | +2.58 | [+1.50; +3.65] | +4.79 | +2.21 |
| MNIST H = 150 | +1.17 | [+0.18; +2.17] | +3.12 | +1.95 |

Removing the cell where `cos_bin`'s fallback is concentrated barely moves the interaction. In that cell the memory hurts `cos_bin` (BloodMNIST H = 250 −5.09, MNIST −7.34 p.p.), as the addendum anticipated, but the result does not rest on it.

## Per cell (descriptive, interaction beyond 2 standard errors over seeds)

| dataset, horizon | `tri_all` gains more | tie | `cos_bin` gains more |
|---|---|---|---|
| BloodMNIST H = 150 | 3 | 16 | 0 |
| BloodMNIST H = 250 | 5 | 14 | 0 |
| BloodMNIST H = 300 | 3 | 16 | 0 |
| MNIST H = 150 | 6 | 13 | 0 |

- No cell favors `cos_bin` at any horizon.
- On BloodMNIST the clear cells are mostly `gaussian_noise` (at H = 250: α 0.05 +12.3, α 0.5 +8.5), plus `trim_attack` and `sign_flipping` at α 0.1 and `fltrust_aligned` at α 0.5 (+3.6, the memory hurting `cos_bin` more than `tri_all`).
- On MNIST they are `trim_attack` α 0.05 (+11.9), `sign_flipping` α 0.05 (+8.7), `fltrust_aligned` α 0.5 (+7.4), `gaussian_noise` α 0.5 (+4.9), `krum_collusion` α 0.05 and `sign_flipping` α 0.1.
- Under `gaussian_noise` the memory helps both rules a lot (`cos_bin` +8 to +15 p.p. on BloodMNIST), but `tri_all` more.

## Reading and caveats

- The result fits block B1: `tri_all` admits about twice as many Byzantine updates as `cos_bin` and excludes far fewer honest ones, so the memory, which down-weights clients excluded recently, has more Byzantine clients to act on in `tri_all`. This mechanism is a hypothesis: neither F3 nor these grids have per-client logs.
- The rule factor is "server cosine alone" against "AND of S_R and the server cosine": it adds a signal as well as the AND. The supported claim is that the memory helps more when S_R enters through the AND, not a statement about AND rules in general.
- The interaction is in accuracy points, not relative terms; part of it comes from a few cells with large effects (mostly `gaussian_noise` on BloodMNIST), and most cells are ties.
- Seeds 62–71 are used for the fourth and last time. The result is exploratory and supports a design claim, not a confirmatory one.
