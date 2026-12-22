# Preregistration: confirmation of the memory × rule interaction (campaign B of P3)

**Status:** confirmatory. Written and hashed on 2026-11-28, before any run on seeds 83–92, together with the exploratory addendum of campaign A (`results/p3_mechanisms/ADDENDUM.md`). Campaign A runs after this freeze and cannot change anything below. The configuration of every arm is frozen as in F3; no hyperparameter is tuned.

## Origin of the hypothesis

The exploratory 2 × 2 on seeds 62–71 ([`results/f3_cos_lam1/RESULT.md`](../f3_cos_lam1/RESULT.md)) found, at BloodMNIST H250, an interaction of +2.12 p.p. (CI95 +1.07; +3.16, 10/10 seeds, two-sided Wilcoxon p = 0.002): the exclusion memory helped `tri_all` (+4.29) more than `cos_bin` (+2.18). Those seeds had been used three times before, so that result only generated the hypothesis tested here, on seeds never used.

## Hypothesis

H1: the interaction between the introduction of S_R through the AND rule and the memory is positive,

I = (A(`tri_all`, λ 2) − A(`tri_all_lam1`, λ 1)) − (A(`cos_bin`, λ 2) − A(`cos_bin_lam1`, λ 1)) > 0,

where A is the global test accuracy. The rule factor adds a signal as well as the AND, so a confirmation supports "the memory helps more when S_R enters through the AND", not a property of agreement rules in general.

## What runs

- **Arms:** `tri_all` (S_R AND server cosine, λ = 2, the frozen TRIAGE configuration), `tri_all_lam1` (λ = 1), `cos_bin` (server cosine alone, λ = 2), `cos_bin_lam1` (λ = 1); binary flags with b = 0.5, uniform weights, root 100 drawn with the seed from the server validation set, g₀ trained by epochs (native server), as in F3.
- **Grid:** the 19 cells of F3 (α ∈ {0.5, 0.1, 0.05} × 7 attacks, without `fltrust_aligned` at α 0.1 and 0.05), clients 0 and 1 Byzantine, seeds 83–92, BloodMNIST (to round 300) and MNIST (to round 150): 4 × 19 × 10 × 2 = 1,520 jobs, with `--instrument` (per-client log and per-round group measures, as described in the campaign A addendum; they do not change the trajectory).
- **Seeds:** 83–92 appear in no output of this repository (checked on 2026-11-28: no `*_seed83.csv` … `*_seed92.csv` under `results/`; seed 82 was used by the F4 prerequisite checks and is excluded).
- **Machine and environment:** the PC, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2` per job, queue `results/p3_queue/` (these jobs first), 8 in parallel, resumable from checkpoints.

## Primary analysis (`scripts/p3_confirmation_analysis.py`, hashed below)

- **Metric and horizon:** accuracy at round 250 on BloodMNIST and at round 150 on MNIST.
- **Unit of analysis:** I computed per cell and seed, in p.p., then averaged over the 19 cells per seed: 10 values per dataset.
- **Test:** per dataset, a one-sided Wilcoxon signed-rank test of H1 (alternative "greater", zero values discarded, exact distribution when there are no ties or zeros, else the normal approximation). Holm correction over the two datasets at family-wise α = 0.05. H1 is confirmed on a dataset when its Holm-adjusted p is below 0.05. The smallest attainable one-sided exact p with 10 seeds is 1/1024 ≈ 0.001.
- **Reported with each test:** the mean I, the two-sided t CI95, the one-sided t 95% lower bound, the number of seeds with I > 0, the raw and the Holm-adjusted p, whatever the outcome.
- **Failures:** a job that fails is rerun with the same command (runs are deterministic and resume from their checkpoint). A seed that still lacks a finite primary value in any arm and cell of a dataset is dropped from that dataset's test, in all four arms, and reported; no imputation.

## Secondary (descriptive, no inference)

- The two simple memory effects and the four arm means at the primary horizons; BloodMNIST H150 and H300.
- Per cell, I beyond 2 standard errors over seeds.
- From the instrumented logs (`scripts/p3_mechanism_logs.py`): honest-exclusion and Byzantine-admission rates, Byzantine weight mass and contribution, cosines with the root and fallback rate, by attack and α, for the four arms. These describe how the memory acts; they are not tested and not read causally.

## Reading

A confirmation on a dataset supports the interaction on that dataset only. A non-significant result is reported as such: the exploratory interaction is then not confirmed on unused seeds. A negative mean is reported with its CI. No outcome changes the frozen configuration of `tri_all`.
