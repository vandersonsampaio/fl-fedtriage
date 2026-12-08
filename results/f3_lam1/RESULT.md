# Result of the memory ablation on the F3 grid (`tri_all` with λ = 1)

**Date:** 2026-11-26. Exploratory, as declared in [`ADDENDUM.md`](ADDENDUM.md) (frozen 2026-11-25 13:56 -0300, hashes in `ADDENDUM.sha256`, all verified unchanged after the grid). Analysis by `scripts/f3_lam1_analysis.py`, output in `analysis/` (`results.txt`, `per_seed.csv`, `per_cell.csv`). Outside every Holm family of F3 and F4; the frozen configuration of `tri_all` (λ = 2) does not change.

## Execution

- **Grid:** 380 of 380 jobs (`tri_all_lam1` × 19 cells × seeds 62–71 × 2 datasets), on the PC, with `OMP_NUM_THREADS=2` per job (the F3 environment), from 2026-11-25 14:41 to 2026-11-26 18:50. No job failed.
- **Interruptions:** drained at 22:00 on 2026-11-25 and resumed with 10 parallel jobs; the PC then shut down at 23:09 (embedded-controller timeouts while reading a temperature sensor, right after the second batch of 10 started). The 10 jobs in flight had not yet written a checkpoint and restarted from round 1 on 2026-11-26 08:22, with 7 parallel jobs. Parallelism does not change the trajectory (threads per job do); no completed output was affected.
- **Pairing:** before the freeze, six F3 `tri_all` jobs rerun with the current code matched F3 bit for bit over 40 rounds (`repro/repro_check.txt`), so each λ = 1 run pairs with its F3 λ = 2 run, differing only in λ.

## Primary and secondary horizons

Difference = `tri_all` (λ = 2) − `tri_all_lam1` (λ = 1), mean over the 19 cells per seed, 10 pairs; two-sided Wilcoxon (smallest attainable p = 0.002).

| dataset, horizon | λ = 2 | λ = 1 | difference (p.p.) | CI95 | seeds won | p |
|---|---|---|---|---|---|---|
| BloodMNIST H = 250 (primary) | 0.6467 | 0.6038 | **+4.29** | [+3.87; +4.72] | 10/10 | 0.002 |
| BloodMNIST H = 150 | 0.6292 | 0.5820 | +4.72 | [+4.16; +5.27] | 10/10 | 0.002 |
| BloodMNIST H = 300 | 0.6463 | 0.6015 | +4.48 | [+4.10; +4.85] | 10/10 | 0.002 |
| MNIST H = 150 (primary) | 0.8853 | 0.8557 | **+2.96** | [+2.41; +3.50] | 10/10 | 0.002 |

By the reading rule of the addendum, the memory contributes to `tri_all`'s accuracy on both datasets: every seed favors λ = 2 at every horizon.

## Per cell (descriptive, beyond 2 standard errors over seeds)

| dataset, horizon | λ = 2 better | tie | λ = 1 better |
|---|---|---|---|
| BloodMNIST H = 150 | 9 | 8 | 2 |
| BloodMNIST H = 250 | 9 | 10 | 0 |
| BloodMNIST H = 300 | 11 | 7 | 1 |
| MNIST H = 150 | 11 | 8 | 0 |

- **Where the memory matters most:** `gaussian_noise` at every α (BloodMNIST H = 250: +24.6, +13.9 and +19.7 p.p. at α 0.05, 0.1 and 0.5; MNIST +8.9 to +10.8). Next come `trim_attack` (BloodMNIST α 0.1 +9.0, MNIST α 0.05 +9.6), `label_flipping` at α 0.1 (+5.9 BloodMNIST, +3.2 MNIST) and `sign_flipping` at α 0.05 on MNIST (+8.8).
- **Where λ = 1 is better:** only BloodMNIST at α 0.5, small, and never at the primary horizon: `fltrust_aligned` −2.5 and `sign_flipping` −1.1 at H = 150, `low_mag_backdoor` −0.9 at H = 300.

## Reading and caveats

- With λ = 1, inclusion depends only on the current round's AND rule; with λ = 2, a client excluded recently re-enters with weight 2^−h. The concentration of the gain under `gaussian_noise`, where `tri_all` includes Byzantine clients with norms far above the honest ones (block B1), is consistent with the memory down-weighting Byzantine clients that alternate between excluded and included. This is a hypothesis: F3 and this grid have no per-client logs, so it was not measured here.
- The result differs from the AdaAggRL decomposition in fl-gradf (B2.6), where memory did not help on average. That decomposition was of a different skeleton (soft weighting, other signals); here the memory acts on top of a binary AND rule that admits about half of the Byzantine updates.
- Seeds 62–71 are used for the third time (after F3 and F4). The result is exploratory and supports a component claim (ablation), not a confirmatory one.
