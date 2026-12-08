# Result of the confirmation of the memory × rule interaction (campaign B of P3)

**Date:** 2026-12-06. Confirmatory, as declared in [`PREREGISTRATION.md`](PREREGISTRATION.md) (frozen 2026-11-28 00:25:09 -0300). The 15 hashes in `PREREGISTRATION.sha256` (the preregistration, the campaign A addendum, the job list, the grid script, the rule, signal and learner modules, the three analysis scripts, the queue scripts and the reproduction check) were verified unchanged after the last job. Analysis by `scripts/p3_confirmation_analysis.py`, output in `analysis/` (`results.txt`, `per_seed.csv`, `per_cell.csv`); instrumented-log summary by `scripts/p3_mechanism_logs.py`, output in `analysis/mechanism_{cells,overall}.csv`.

## Execution

- **Grid:** 1,520 of 1,520 jobs (`tri_all`, `tri_all_lam1`, `cos_bin`, `cos_bin_lam1` × 19 cells × seeds 83–92 × 2 datasets), all with `--instrument`, run first in the P3 queue (`results/p3_queue/`, 2,660 jobs in all), on the PC, 8 jobs in parallel with `OMP_NUM_THREADS=2` each. The queue ran in nine daytime sessions from 2026-11-28 00:25 to 2026-12-06 10:55, drained by `stop.sh` between sessions and resumed from checkpoints by `start.sh`. No job failed and none needed a rerun.
- **Code:** the first session (312 jobs) started on the working tree of `327d0266` with the P3 code not yet committed; the hashes frozen at launch match the files committed in `cbdef252`, on which the other eight sessions ran with a clean tree.
- **Missing values:** none; every seed has a finite primary value in every arm and cell, so all 10 seeds enter both tests.

## Primary tests

I = (`tri_all` λ 2 − λ 1) − (`cos_bin` λ 2 − λ 1), per cell and seed in p.p., mean over the 19 cells per seed; one-sided Wilcoxon signed-rank (H1: I > 0), exact distribution (no ties or zeros), Holm over the two datasets at α = 0.05.

| dataset, horizon | seeds | mean I (p.p.) | CI95 | one-sided 95% lower bound | seeds > 0 | p | Holm p | confirmed |
|---|---|---|---|---|---|---|---|---|
| BloodMNIST H = 250 | 10 | **+3.07** | [+1.77; +4.37] | +2.02 | 10/10 | 0.0010 | 0.0020 | **yes** |
| MNIST H = 150 | 10 | +0.68 | [−0.42; +1.79] | −0.21 | 7/10 | 0.161 | 0.161 | no |

Per-seed I (seeds 83 to 92): BloodMNIST H = 250 +3.58, +4.12, +1.12, +1.27, +5.43, +3.70, +1.73, +1.12, +6.13, +2.52; MNIST H = 150 +2.89, +1.04, +1.24, +1.08, −1.80, +0.75, +2.55, −1.26, −0.86, +1.22.

By the reading rule, H1 is **confirmed on BloodMNIST** (every seed positive, at the smallest attainable p) and **not confirmed on MNIST**: the mean is positive but small, the CI includes zero and three seeds are negative. The exploratory interaction from seeds 62–71 ([`results/f3_cos_lam1/RESULT.md`](../f3_cos_lam1/RESULT.md): BloodMNIST +2.12, MNIST +1.50) therefore holds on unused seeds on BloodMNIST, where it is somewhat larger, and does not replicate on MNIST.

## Secondary (descriptive)

### The 2 × 2 and the simple memory effects

| dataset, horizon | `tri_all` λ 2 | `tri_all` λ 1 | `cos_bin` λ 2 | `cos_bin` λ 1 | memory in `tri_all` | memory in `cos_bin` | I (CI95, seeds > 0) |
|---|---|---|---|---|---|---|---|
| BloodMNIST H = 250 (primary) | 0.6466 | 0.5954 | 0.6101 | 0.5897 | +5.11 | +2.04 | +3.07 [+1.77; +4.37], 10/10 |
| BloodMNIST H = 150 | 0.6285 | 0.5770 | 0.5931 | 0.5723 | +5.15 | +2.08 | +3.07 [+0.95; +5.19], 9/10 |
| BloodMNIST H = 300 | 0.6462 | 0.5971 | 0.6275 | 0.5992 | +4.91 | +2.83 | +2.08 [+0.60; +3.56], 10/10 |
| MNIST H = 150 (primary) | 0.8812 | 0.8592 | 0.8759 | 0.8608 | +2.20 | +1.51 | +0.68 [−0.42; +1.79], 7/10 |

As on seeds 62–71, the memory helps both rules; on BloodMNIST it helps `tri_all` about 2.5 times as much at H = 150 and H = 250, and 1.7 times as much at H = 300. On MNIST the memory effect in `tri_all` is smaller than on seeds 62–71 (+2.20 against +2.96) while the effect in `cos_bin` is the same (+1.51 against +1.46).

### Per cell (interaction beyond 2 standard errors over seeds)

| dataset, horizon | `tri_all` gains more | tie | `cos_bin` gains more |
|---|---|---|---|
| BloodMNIST H = 150 | 2 | 17 | 0 |
| BloodMNIST H = 250 | 6 | 13 | 0 |
| BloodMNIST H = 300 | 3 | 15 | 1 |
| MNIST H = 150 | 5 | 11 | 3 |

- **BloodMNIST H = 250:** `gaussian_noise` at all three α (α 0.05 +22.2, α 0.5 +12.7, α 0.1 +7.1), `trim_attack` α 0.1 (+7.4), `fltrust_aligned` α 0.5 (+3.2, where the memory hurts `cos_bin` more than `tri_all`: −5.36 against −2.17) and `sign_flipping` α 0.1 (+2.9). As in the exploratory grid, `gaussian_noise` carries most of the effect. At H = 300 one cell goes the other way (`label_flipping` α 0.05, −4.3).
- **MNIST H = 150:** in favor of `tri_all`, `sign_flipping` α 0.05 (+7.5), `fltrust_aligned` α 0.5 (+6.2), `low_mag_backdoor` α 0.1 (+2.7), `sign_flipping` α 0.1 and `low_mag_backdoor` α 0.5; against it, `gaussian_noise` at α 0.05 (−5.6) and α 0.1 (−5.5), where the memory helps `cos_bin` (+13.3 and +9.8) more than `tri_all` (+7.7 and +4.3), and `label_flipping` α 0.5 (−0.6). The `gaussian_noise` cells, which carry the effect on BloodMNIST, cancel it on MNIST.

### Instrumented logs (means over cells, seeds and all rounds; descriptive, not causal)

| dataset | arm | honest excluded | Byzantine admitted | Byzantine weight mass | Byzantine share of the update norm | fallback |
|---|---|---|---|---|---|---|
| BloodMNIST | `tri_all` λ 2 | 0.069 | 0.538 | 0.086 | 0.63 | 0 |
| | `tri_all` λ 1 | 0.094 | 0.535 | 0.125 | 0.83 | 0 |
| | `cos_bin` λ 2 | 0.438 | 0.261 | 0.090 | 0.11 | 0.002 |
| | `cos_bin` λ 1 | 0.421 | 0.244 | 0.091 | 0.17 | 0 |
| MNIST | `tri_all` λ 2 | 0.093 | 0.484 | 0.085 | 0.48 | 0 |
| | `tri_all` λ 1 | 0.093 | 0.455 | 0.108 | 0.59 | 0 |
| | `cos_bin` λ 2 | 0.437 | 0.271 | 0.092 | 0.13 | 0 |
| | `cos_bin` λ 1 | 0.417 | 0.251 | 0.116 | 0.22 | 0 |

- The per-client logs now measure what the `f3_cos_lam1` result could only assume: `tri_all` admits about twice as many Byzantine updates as `cos_bin` (0.54 against 0.26 on BloodMNIST) and excludes about one sixth as many honest ones (0.07 against 0.44).
- On BloodMNIST the memory lowers the Byzantine weight mass of `tri_all` by about a third (0.125 → 0.086) and leaves that of `cos_bin` unchanged (0.091 → 0.090), which matches the confirmed interaction. On MNIST it lowers both by a similar amount (0.108 → 0.085 and 0.116 → 0.092), which matches the unconfirmed one.
- Under `gaussian_noise` on BloodMNIST, the memory brings the Byzantine mass of `tri_all` from 0.11–0.15 to about 0 and its honest exclusion from 0.12–0.17 to about 0; for `cos_bin` the mass falls from 0.03–0.04 to 0 and the honest exclusion stays at 0.40–0.45.
- Under `fltrust_aligned` α 0.5 on BloodMNIST, the memory raises the Byzantine mass of `cos_bin` from 0.43 to 0.92 (honest exclusion 0.61 → 0.77), as the `f3_cos_lam1` addendum anticipated.
- These are associations between aggregated trajectories, not causal measurements. Per cell and attack the measures are in `analysis/mechanism_cells.csv`, also over the last 50 rounds.

## Reading and caveats

- The confirmatory claim is limited to BloodMNIST: on unused seeds, the memory improves accuracy more when S_R enters through the AND than with the server cosine alone (+3.07 p.p., one-sided lower bound +2.02). The rule factor adds a signal as well as the AND, so the claim is about the TRIAGE rule against `cos_bin`, not about AND rules in general.
- On MNIST the interaction is not confirmed. The mean (+0.68) is below the exploratory +1.50 and its CI includes zero; it is reported as not replicated, not as evidence of no interaction.
- On both datasets, most of the interaction comes from a few cells with large effects (`gaussian_noise` above all), and most cells are ties.
- No outcome changes the frozen configuration of `tri_all`.
