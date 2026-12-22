# Preregistration: confirmation of the AND − OR memory interaction (campaign C of P3)

**Status:** frozen on 2026-12-07, after the pilot and before any run on the confirmation seeds, with the SHA-256
hashes of the files listed in §8 (`PREREGISTRATION.sha256`). The machine pilot of §5 runs on development seed 72 before the freeze and cannot
change §1–§4 or §6–§8. The configuration of every arm is frozen as in F3; no hyperparameter is tuned.

## 1. Origin of the hypothesis

The exploratory factorial of campaign A ([`results/p3_mechanisms/RESULT.md`](../p3_mechanisms/RESULT.md),
seeds 62–71, used five times before) crossed four exclusion rules with λ ∈ {1, 2}. Under the AND rule the memory
helped (+4.29 p.p. on BloodMNIST H250, +2.96 on MNIST H150); under the OR rule of the same two signals it hurt
(−3.66 and −0.64). The interaction was +7.96 p.p. (CI95 +6.56; +9.35, 10/10 seeds) and +3.59 (+2.44; +4.75, 10/10).
Descriptively it survived removing any one attack family (smallest value +5.94 and +2.43, both without Gaussian
noise, 10/10 seeds each) and was larger at α 0.05 and 0.1 than at α 0.5. These results only generated the
hypothesis tested here.

AND and OR use the same signals (S_R and the server cosine) and the same thresholds, so this contrast changes only
how the signals combine. It complements the AND − cosine interaction of campaign B
([`results/p3_confirmation/RESULT.md`](../p3_confirmation/RESULT.md)), which also changes the set of signals and was
confirmed on BloodMNIST only.

## 2. Hypothesis

H1, per dataset: the memory helps the AND rule more than the OR rule of the same signals,

I = (A(`tri_all`, λ 2) − A(`tri_all_lam1`, λ 1)) − (A(`tri_any`, λ 2) − A(`tri_any_lam1`, λ 1)) > 0,

where A is the global test accuracy (the unweighted mean of the ten clients' local test accuracies). A confirmation
supports a dependence of the memory's effect on the combination rule, for these two signals, this model and these
attacks; it is not a claim about agreement rules in general.

## 3. What runs

- **Arms:** `tri_all` (S_R AND server cosine, λ = 2, the frozen TRIAGE configuration), `tri_all_lam1` (λ = 1),
  `tri_any` (S_R OR server cosine, λ = 2), `tri_any_lam1` (λ = 1). Binary flags with b = 0.5, uniform weights,
  root of 100 samples drawn with the seed from the server validation set, g₀ trained by epochs (native server
  steps), as in F3 and campaigns A and B. The four configurations are those of `scripts/triage_grid.py`.
- **Grid:** the 19 cells of F3 (α ∈ {0.5, 0.1, 0.05} × 7 attacks, `fltrust_aligned` at α 0.5 only), clients 0 and
  1 Byzantine out of 10, full participation, with `--instrument`.
- **Seeds and horizons:** BloodMNIST seeds 93–102, run to round 250; MNIST seeds 93–112, run to round 150.
  4 × 19 × (10 + 20) = 2,280 jobs (`jobs.txt`). BloodMNIST stops at the primary horizon, so H300 is not reported.
- **Seeds unused:** no output of this repository has seeds 93–112 (checked on 2026-12-07: no `*_seed93.csv` …
  `*_seed112.csv` under `results/`). Seeds 120–124 and 200–209 are used or reserved elsewhere and are not touched.
- **Why 20 seeds on MNIST:** the AND − cosine interaction on MNIST shrank from +1.50 (exploratory) to +0.68 (campaign
  B). Simulated power of the one-sided exact Wilcoxon at α = 0.025 (the strictest Holm step), with the per-seed
  standard deviation of campaign A (1.62 p.p.): if the MNIST effect shrinks to one half, 0.86 with 10 seeds and 0.99
  with 20; to one third, 0.53 and 0.85. On BloodMNIST (SD 1.95 p.p.), 10 seeds give 0.95 at one third.

## 4. Primary analysis (`scripts/p3_and_or_analysis.py`, hashed below)

- **Metric and horizon:** accuracy at round 250 on BloodMNIST and at round 150 on MNIST.
- **Unit of analysis:** I per cell and seed, in p.p., averaged over the 19 cells per seed: 10 values on BloodMNIST,
  20 on MNIST.
- **Test:** per dataset, one-sided Wilcoxon signed-rank test of H1 (alternative "greater", zero values discarded,
  exact distribution when there are no ties or zeros, else the normal approximation). Holm correction over the two
  datasets at family-wise α = 0.05. H1 is confirmed on a dataset when its Holm-adjusted p is below 0.05.
- **Reported with each test, whatever the outcome:** the mean I, the two-sided t CI95, the one-sided t 95% lower
  bound, the number of seeds with I > 0, the raw and the Holm-adjusted p.
- **Failures:** a failed job is rerun with the same command on the same machine (runs are deterministic and resume
  from their checkpoint). A seed that still lacks a finite primary value in any arm and cell of a dataset is dropped
  from that dataset's test, in all four arms, and reported; no imputation.

## 5. Machine, environment and pilot

- **Machine:** the whole campaign runs on the VM `mf-demo-data` (Intel Xeon Gold 5218, 8 vCPUs, Ubuntu 24.04), and
  nothing of it runs elsewhere. A test on 2026-11-28 found accuracy and per-round decisions identical to the PC over
  40 rounds, but S_R differing in the last bits across the two machines; with every pair formed on one machine, that
  difference cannot enter a contrast.
- **Container and load:** every job runs in the Docker container `triage-c` (image `triage-c:1`, built from
  `env/Dockerfile` on base `python:3.11.6-slim@sha256:cc758519481092eb5a4a5ab0c1b303e288880d59afc601958d19e95b300bc86b`),
  started by `run_vm.sh` with `--cpuset-cpus=2-7 --memory=20g` and `/root/fl-triage` mounted at `/work`; vCPUs 0–1
  are left to the services the VM hosts. Inside it, 6 jobs in parallel, `nice -n 19`, one thread per job
  (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, TensorFlow intra- and inter-op pools),
  `PYTHONHASHSEED=0`.
- **Code:** the files of commit `3a08cabb`, whose `src/` and `scripts/triage_grid.py` are identical to `cbdef252`,
  the code of campaigns A and B. The VM has no git checkout; `CODE.sha256` lists the hashes of every file under
  `src/` and `scripts/`, checked by the queue at every start.
- **Environment:** Python 3.11.6 and the PC's versions of every package the code imports (`env/requirements.txt`,
  pinned; transitive dependencies constrained by `env/constraints.txt`, the PC's freeze without the GPU and
  notebook packages). The image's `pip freeze` is in `env/freeze_vm.txt`; every package it shares with the PC has
  the PC's version (TensorFlow 2.21.0, Keras 3.14.1, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.3, scikit-learn 1.9.0).
- **Pilot (development seed 72, before the freeze, not analysed for H1):** the four arms on both datasets for 40
  rounds, each run twice. It must show (a) identical per-round accuracy and decisions between the two runs of each
  job, and (b) the time per round, from which the duration of the campaign is re-estimated. If (a) fails, the
  campaign does not start on this machine.
- **Pilot result (2026-12-07, `pilot/pilot.txt`, `pilot/pilot_times.txt`):** (a) passed: the 24 files of the two
  runs (per-round accuracy, per-client log and per-round group measures of the 8 jobs) are identical, timing
  columns excluded. (b) With 6 jobs in parallel: 15.5–15.6 s per round on BloodMNIST and 16.6–16.7 s on MNIST,
  about 2.6 times the PC's time per job; projected duration ≈ 313 h (≈ 13 days) of wall clock. The campaign stays
  on the VM as planned; the duration changes nothing in §1–§4 or §6–§8.

## 6. Secondary (descriptive, no inference)

- The simple memory effects, the arm means, AND − OR at each λ, BloodMNIST H150, and the per-cell interaction beyond
  2 standard errors over seeds.
- From the instrumented logs, for the four arms on the same seeds: ESS_H, P_B, the bounded share
  S_B = ‖G_B‖ / (‖G_B‖ + ‖G_H‖), honest-exclusion, Byzantine-admission and fallback rates, with the AND − OR and
  λ 2 − λ 1 contrasts paired by cell and seed. The definitions are those of `scripts/p3_final_analysis.py` (applied
  weights after the uniform fallback, undefined rounds left out and counted). Campaigns A and B compared AND and OR
  on different seeds; this is the first paired comparison. These measures describe how the memory acts; they are
  not tested and not read causally.

## 7. Reading

A confirmation on a dataset supports the interaction on that dataset only. A non-significant result is reported as
such: the exploratory interaction is then not confirmed on unused seeds. A negative mean is reported with its CI. No
outcome changes the frozen configuration of `tri_all`, and no other campaign is run on these seeds.

## 8. Frozen files (`PREREGISTRATION.sha256`)

This document, `jobs.txt`, `CODE.sha256` (every file under `src/` and `scripts/` on the VM, checked against commit
`3a08cabb`), `scripts/p3_and_or_analysis.py`, `scripts/p3_final_analysis.py` (definitions used by §6),
`scripts/triage_grid.py`, `src/triage/rule.py`, `src/triage/signals.py`, `src/triage/learner.py`, `run_vm.sh`, the
queue scripts in `queue/`, the environment files in `env/` (`Dockerfile`, `requirements.txt`, `constraints.txt`,
`freeze_vm.txt`) and the pilot files `pilot/pilot.sh`, `pilot/pilot_compare.py`, `pilot/pilot.txt` and
`pilot/pilot_times.txt`.
