# Preregistration: AND, OR and memory on the CNN, BloodMNIST

**Status:** frozen on 2026-12-22, before any run on the confirmation seeds, with the SHA-256 hashes of the files in §8
(`PREREGISTRATION.sha256`). The configuration of every arm is that of the development runs.

## 1. Origin of the hypotheses

Campaign C ([`results/p3_and_or_confirmation`](../p3_and_or_confirmation/RESULT.md)) confirmed, on the logistic model,
that the memory helps the AND rule more than the OR rule of the same two signals (S_R and the server cosine). S_R does
not run on the CNN. The signal check ([`results/cnn_signals`](../cnn_signals/PLAN.md)) kept the negative distance to
the median (`neg_median_distance`) as the second signal, and the development runs
([`results/cnn_dev`](../cnn_dev/PLAN.md), seeds 115–117, 3 seeds) passed both items of a gate fixed before them:

| development, round 250, 19 attack cells (p.p.) | seed 115 | seed 116 | seed 117 | mean |
|---|---|---|---|---|
| interaction I | +10.15 | +8.22 | +9.18 | +9.18 |
| AND with memory − cosine alone | +3.38 | +2.45 | +2.46 | +2.76 |
| interaction I without `gaussian_noise` | +0.58 | +0.57 | +3.21 | +1.45 |

About 87% of the development interaction comes from `gaussian_noise`, under which AND without memory falls to 23.4%
accuracy and AND with memory stays at 77.0%. Without that attack, I was positive in 9 of the 16 remaining cells. This
was seen before writing this document and is the reason for H3. These data generated the hypotheses; they are not
pooled with the confirmation data.

## 2. Hypotheses

A is the global test accuracy at round 250 (the unweighted mean of the ten clients' local test accuracies), in p.p.

- **H1 (primary), interaction:** I = (A(`cos_dist_all`) − A(`cos_dist_all_lam1`)) − (A(`cos_dist_any`) −
  A(`cos_dist_any_lam1`)) > 0, over the 19 attack cells.
- **H2 (primary), non-inferiority:** A(`cos_dist_all`) − A(`cos_bin`) > −1 p.p., over the 19 attack cells. The margin
  is that of the development gate and of the earlier non-inferiority tests.
- **H3 (key secondary), interaction beyond Gaussian noise:** I > 0 over the 16 attack cells without `gaussian_noise`.

## 3. What runs

- **Arms of the hypotheses:** `cos_dist_all` (server cosine AND median distance, λ = 2), `cos_dist_all_lam1` (λ = 1),
  `cos_dist_any` (OR, λ = 2), `cos_dist_any_lam1` (OR, λ = 1), and `cos_bin` (server cosine alone, λ = 2). Binary flags
  with b = 0.5, uniform weights, with `--instrument`.
- **References (descriptive):** `fltrust` (native server steps), `median`, `fedavg`.
- **Setting:** small CNN, 5 local epochs, BloodMNIST, 250 rounds, root of 100 samples, 10 clients with full
  participation, clients 0 and 1 Byzantine: the configuration of the development runs. Nothing is tuned.
- **Cells:** the 22 of the development runs: 19 attack cells (α ∈ {0.5, 0.1, 0.05} × `trim_attack`, `krum_collusion`,
  `low_mag_backdoor`, `sign_flipping`, `gaussian_noise`, `label_flipping`; `fltrust_aligned` at α 0.5 only) and 3
  attack-free ones (one per α), which enter no hypothesis.
- **Seeds:** 130–139. 8 systems × 22 cells × 10 seeds = 1,760 jobs. No output under `results/` has these seeds
  (checked on 2026-12-22); 125–129 and 160–199 are used in P2, and 200–209 are reserved.
- **Order:** first the five arms of the hypotheses, seed by seed (1,100 jobs), then the references, seed by seed (660).
  If time runs out, only references are cut, whole systems at a time, and the cut is reported.

**Number of seeds.** Simulated power of the one-sided exact Wilcoxon with normal per-seed values. H1 and H2 at α = 0.025
(the strictest Holm step), H3 at 0.05. The development standard deviations (0.97, 0.53 and 1.52 p.p.) come from 3 seeds
and are very uncertain, so larger ones are included.

| hypothesis | assumed mean, SD (p.p.) | 10 seeds | 20 seeds |
|---|---|---|---|
| H1 | +4.6 (half), 2.0 | 1.00 | 1.00 |
| H1 | +3.06 (one third), 3.0 | 0.80 | 0.99 |
| H2 | +1.38 (half; +2.38 above the margin), 1.1 | 1.00 | 1.00 |
| H2 | 0 (equal to the cosine; +1 above the margin), 1.1 | 0.70 | 0.96 |
| H3 | +1.45 (as in development), 1.5 | 0.83 | 0.99 |
| H3 | +1.45, 2.5 | 0.47 | 0.79 |
| H3 | +0.72 (half), 1.5 | 0.35 | 0.63 |

Ten seeds serve H1 and H2. H3 is underpowered if its effect shrinks, so a non-significant H3 is inconclusive.

## 4. Analysis of the hypotheses

- **Unit:** the contrast per cell and seed, averaged over the cells of the hypothesis within each seed: 10 values.
- **Tests:** one-sided exact Wilcoxon signed-rank on I (H1), on the difference plus 1 p.p. (H2), and on I without
  `gaussian_noise` (H3). Zeros are discarded; with ties or zeros, the normal approximation is used.
- **Multiplicity:** Holm over H1 and H2 at family-wise α = 0.05. H3 is tested at 0.05 only if both H1 and H2 are
  confirmed; otherwise it is reported without a confirmatory reading. This keeps the family-wise error over the three
  at 0.05.
- **Reported in every case:** mean, two-sided t CI95, one-sided t 95% lower bound, seeds in the direction of the
  hypothesis, raw p, and Holm-adjusted p for H1 and H2.
- **No interim look:** no accuracy is read or compared before the five arms are complete. Progress checks see only job
  counts, return codes and times. No seed is added after the results are seen.
- **Failures:** a failed job is rerun with the same command and seed. A seed that still lacks a finite value in any of
  the five arms and 19 attack cells is dropped from the three tests, in all arms, and reported. No imputation.

## 5. Descriptive, no inference

- Simple memory effects, AND − OR at each λ, arm means, and the mean accuracy of rounds 241–250.
- Contrasts per attack, per α and per cell, and the interaction leaving out each attack in turn.
- The attack-free cells: accuracy and honest exclusion.
- `cos_dist_all` against `fltrust`, `median` and `fedavg`. FLTrust runs with native server steps, so this is not a
  comparison under step parity.
- From the instrumented logs, for the five arms: honest exclusion, Byzantine admission, fallback, ESS_H, P_B and S_B,
  with the definitions in `scripts/cnn_confirmation_analysis.py` (those of the development analysis);
  undefined rounds are left out and counted.

## 6. Machine and environment

VM `mf-demo-data`, all jobs on it; image `triage-c:1`, vCPUs 2–7, 20 GB, 6 jobs in parallel, one thread each, oneDNN
on, no GPU, `PYTHONHASHSEED=0`. The simulation code (`src/`, `scripts/triage_grid.py`) is that of the development runs,
checked by the launcher against `CODE.sha256`. Repeated and resumed runs were identical on this machine. Expected
duration: about 12 days, from the ~3,550 s per job of the development runs and from 13.5 s per round for `fltrust`,
`median` and `fedavg` (10 rounds each on development seed 115, 3 jobs in parallel, measured on 2026-12-22 before the
freeze and not analysed).

## 7. Reading

- **H1 confirmed:** on this CNN, dataset, pair of signals and set of attacks, the memory helps AND more than OR. It is
  not a claim about CNNs or agreement rules in general.
- **H1 confirmed, H3 not:** the interaction is reported as established for the average over the attack set, which
  includes Gaussian noise, and not established beyond that attack.
- **H1 not confirmed:** the interaction is reported as not confirmed on the CNN.
- **H2 confirmed:** AND with memory is not worse than the cosine alone by more than 1 p.p. Superiority is not tested;
  the CI is reported.
- **H2 not confirmed:** non-inferiority was not shown; this is a limit of the composition on the CNN.

No outcome changes the configuration of any arm, and no other campaign uses these seeds.

## 8. Files to freeze (`PREREGISTRATION.sha256`)

This document, `jobs.txt`, `CODE.sha256`, `scripts/cnn_confirmation_analysis.py`, `run_vm.sh` and the scripts in
`queue/`.
