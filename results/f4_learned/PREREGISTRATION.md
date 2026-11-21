# Preregistration: TRIAGE (`tri_all`) against the learned defenses, and server cost (block F4)

**Status:** draft for the freeze, consolidated on 2026-11-21. It is frozen when the author approves it: the SHA-256 of this file, of `jobs.txt`, `cost_jobs.txt`, the analysis script and the code it relies on go to `PREREGISTRATION.sha256`, before any job on seeds 62–71.

The confirmation (`results/f3_confirmation/`) compared `tri_all` with the fixed rules, the single signals and FLAME. This document fixes how `tri_all` is compared with the learned defenses, which pick or weight aggregation rules with a learned policy, and with FLTrust under step parity, and how the server cost per round is measured (requirement R4). Differential privacy on the server update, adaptive attacks and other datasets need development first and have preregistrations of their own.

## 1. What is fixed

- **Setting:** the same as the confirmation.
  - Logistic model, 10 clients, with clients 0 and 1 Byzantine.
  - The 19 attack cells, seeds 62–71.
  - Canonical root: 100 samples from the server validation set, drawn with the seed.
  - BloodMNIST run for 300 rounds, MNIST for 150.
- **Server step parity for every system** (decision of 2026-11-19): the server trains its root update with the clients' median number of local steps (`--server_steps median`; output tag `@stmedian`). Step parity did not put `tri_all`'s claims at risk on seeds 72–76, at root 100 or at root 20 (`results/tri_all_step_parity/RESULT.md`, `results/tri_all_root20/RESULT.md`). For systems that never train on the root (`adaaggrl`, `adabfl`), the flag changes nothing (checked on vm3, §7).
- **`tri_all` runs again, inside this grid (`tri_all@par`).** F3's `tri_all` was native and run on the PC, so it is not the configuration compared here; F3 stays the confirmation of the native configuration. Otherwise the configuration is the frozen one: exclusion only when both the inversion score and the server cosine flag the client, b = 0.5, λ = 2, uniform weights, no second stage, no norm cap.
- **`fltrust@par` runs in this grid** as the strongest fixed reference (decisions of 2026-11-19 and 2026-11-21) and is tested against `tri_all@par` (L8).
- **Machine: vm3**, for every job of the grid and of the cost measurement, so that all paired differences are within one machine (decision of 2026-11-21). Environment: 1 thread per process (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), `CUDA_VISIBLE_DEVICES=""`, `PYTHONHASHSEED=0`, `OPENBLAS_CORETYPE=Haswell`, `ONEDNN_MAX_CPU_ISA=AVX2`, the dispatcher of the previous grids with 4 processes.
- **The root scenario `@r20` is not part of this comparison.**

## 2. Systems

| system | what it learns | configuration |
|---|---|---|
| `gradf` | GRADF v1: DQN that picks one of 7 rules per round from a detection state, plus hardening layers | as published in P1. The attack classifier and the selector are pretrained for 8 rounds on the participants and the attack of the cell, so the pretraining knows the attack type: an advantage given to the baseline. The latency feature of the state is constant (deviation required for determinism, `results/determinism`). Hardening: magnitude threshold τ = 5.0 and DP ε = 50 on MNIST (P1); τ = 15.38 (largest honest norm in B1, seeds 72–76) and ε = 77.43 (50 × √(18,824/7,850), P1's rule for CIFAR-10) on BloodMNIST. ε decay over 20 rounds at P1's 15-round reference, scaled with the horizon (A1): 400 rounds on BloodMNIST, 200 on MNIST (`scaled_eps_decay`). |
| `fedstrategist` | LinUCB bandit that picks one of 7 rules per round | the 7-rule arsenal and GRADF's shared detection (variant b of fl-gradf E2), reward = change in accuracy |
| `adaaggrl` | AdaAggRL, in-house implementation: TD3 policy over continuous aggregation weights, driven by gradient-inversion and MMD cues | random CNN feature extractor with the input shape of each dataset (A2: the official extractor is affine and of unstated origin, and the pretrained one did worse in P1); TD3 state 10 × 4, permuted as in the official code |
| `tars` | TARS (Ahmed et al., 2025): per-client trust and tabular Q-learning over aggregation rules | as in fl-gradf (`src/defense/tars_selector.py`); its exploration already decays over `n_rounds` |
| `adabfl` | AdaBFL (Tang, Liu & Huang, 2026): filtering, trimmed-mean clipping and adaptive fusion weights | AdaBFL-1, as in fl-gradf (`src/defense/adabfl_aggregator.py`); kept in the learned family because its fusion weights adapt online (A4) |
| `random` | — | picks one of the 7 rules uniformly at random in each round; descriptive reference |
| `tri_all` | — | §1 |
| `fltrust` | — | FLTrust on the canonical root, step parity |

- **The 7-rule arsenal** is FedAvg, FedProx, Median, Trimmed Mean, FLTrust (on the canonical root), Clustering and Krum.
- **No tuning on seeds 62–71.** Every hyperparameter is the default of the fl-gradf implementation or the value fixed above. Nothing is changed after any result on these seeds has been seen.
- **The official AdaAggRL is not run.** Its code uses its own partition, attacks and client sampling, and it cannot run on the 19 cells without being rewritten, at which point it would no longer be the official code. It is reported descriptively from the fl-gradf audit: with the official code and horizon, TD3 does not beat a fixed action or a random one.
- **Grid:** 8 systems × 19 cells × 10 seeds × 2 datasets = 3,040 jobs (`jobs.txt`, generated by `scripts.triage_grid jobs ... --server_steps median` with the environment prefix removed). Output: `raw/<dataset>/<system>@stmedian/`.

## 3. Hypotheses

**Best learned defense:** among `gradf`, `fedstrategist`, `adaaggrl`, `tars` and `adabfl`, the one with the highest overall mean on seeds 62–71, chosen separately for each dataset at its primary horizon. Choosing the reference on the same seeds favors the reference, so it makes L1 and L2 harder for `tri_all` (A5).

**Primary:**
- **L1 (BloodMNIST, H = 250):** `tri_all` > the best learned defense.
- **L2 (MNIST, H = 150):** `tri_all` is not inferior to the best learned defense, with a 1 p.p. margin (one-sided test of difference > −1 p.p.).

**Secondary (BloodMNIST, H = 250), one family under Holm:**
- **L3–L7:** `tri_all` > each of the five learned defenses.
- **L8:** `tri_all` > `fltrust`. This repeats on F4's grid, with step parity on both sides and on one machine, the F3 claim against FLTrust.

**Cost (R4):**
- **C1:** the server time per round of `tri_all` is lower than that of `adaaggrl`, on both datasets.
- **C2 (descriptive, A3):** the ratio of `tri_all`'s server time to that of `fltrust` and of `flame`, with CI95, on both datasets. No bound is tested: it states the overhead of the inversion score, and the logistic model is declared as the best case for that overhead.

**Descriptive, no test:**
- each learned defense against `fltrust` and against `random`, with CI95;
- the best learned defense against `fltrust`, with CI95: whether any learned defense beats the strongest fixed rule. Not tested: a non-rejection would not show equivalence, and no equivalence margin is fixed;
- MNIST, H = 150: `tri_all` − `fltrust`, with CI90;
- per cell, wins, ties and losses of `tri_all` against the best learned defense, beyond 2 standard errors over seeds;
- BloodMNIST at rounds 150 and 300;
- the server time per round of every measured system (§4), and the pretraining time of `gradf` and `fedstrategist`.

## 4. Cost measurement

- **Isolation:** one job at a time on vm3, after the grid has finished and with nothing else running, with the same environment as the grid (1 thread per process), so that grid, pilot and cost measurement are comparable.
- **Systems (13):** `tri_all`, `cos_bin`, `sr_bin`, `cosserver_only`, `fltrust`, `fedavg`, `flame`, `gradf`, `fedstrategist`, `adaaggrl`, `tars`, `adabfl`, `random`, all with `--server_steps median`.
- **Runs:** cells α = 0.1 `sign_flipping` and α = 0.5 `gaussian_noise`; seeds 62, 63 and 64; both datasets; 30 rounds each. 156 runs (`cost_jobs.txt`). Output: `cost/raw/`.
- **Measure:** the server time of a round (`server_sec`) is the round's wall time minus the clients' update time; it covers the signals, the policy, the aggregation and the per-round test evaluation, which is the same for every system. Each run gives the median over rounds 6–30, after a 5-round warm-up. Pretraining is timed separately (`pretrain_sec`).
- **Test for C1:** one-sided paired Wilcoxon over the 6 (cell, seed) pairs of each dataset (`adaaggrl` − `tri_all` > 0). C1 holds if `tri_all` is faster on both datasets at α = 0.05.
- **C2:** geometric mean of the per-pair ratio, CI95 with t on the log ratios over the 6 pairs.

## 5. Analysis

- **Unit:** the mean over the 19 cells for each seed, paired by cell and seed, as in the confirmation.
- **L1 and L3–L8:** one-sided paired Wilcoxon over the 10 per-seed means, α = 0.05. Holm over L3–L8 (six hypotheses).
- **L2:** one-sided t test of the per-seed mean difference against −1 p.p., α = 0.05; the TOST p and the 90% interval are reported with it.
- **Script:** `scripts/f4_analysis.py`, written and tested on synthetic data before the freeze, hash in `PREREGISTRATION.sha256`. It stops if any run is missing.

## 6. Decision rule

- **R1 holds against the learned defenses** if L1 is significant and L2 holds.
- **R4 holds** if C1 holds.
- L3–L8 and C2 do not enter the decision.
- **If R1 or R4 fails:** the frozen configuration is not changed. The result is reported as a limitation of the thesis. No return to development is opened for it, because the configuration was confirmed on these seeds and is not reopened.

## 7. Prerequisites (done, no seed from 62–71)

1. **Integration.** The learned defenses and `random` run through `scripts/triage_grid.py`, with the same partitions, root, attacks, Byzantine clients and model as the confirmation, on both datasets (A7).
2. **Parity with the reference implementation.** On MNIST, 5 rounds, seed 42, every learned defense in `triage_grid` gives the same trajectory as `scripts/determinism_check.py`, |Δ| = 0 (A8, PC).
3. **Determinism on the F4 machine.** On vm3, the 8 systems of the grid, both datasets, `label_flipping` α 0.05, seed 82, 6 rounds, step parity, run twice in fresh processes: |Δ| = 0 in all 16 pairs. The same runs in native mode differ for every system that trains on the root and are identical for `adaaggrl` and `adabfl`, so step parity reaches the systems it should (`prereq_vm3/SUMMARY.md`).
4. **Cost instrumentation.** `server_sec` and `pretrain_sec` are recorded per round; `tri_all`'s trajectories are unchanged by the instrumentation (A10).
5. **Timing pilot.** On vm3, seed 82, `sign_flipping` α 0.1, 10 rounds, 4 jobs at a time (`prereq_vm3/SUMMARY.md`). No accuracy from it is used.

## 8. Termination clause

- There is a single run of the grid on seeds 62–71, and a single cost measurement.
- After any result has been seen, nothing is adjusted: not the configuration of any system, the horizons, the arsenal or the set of systems.
- Jobs that fail from an infrastructure error are rerun with the same configuration on vm3, and each rerun is logged. If vm3 becomes unavailable before the grid ends, the remaining jobs and the jobs already done are not mixed across machines: the grid is rerun in full on one other machine, and the change is recorded in an addendum before the rerun.
- A system that fails on a dataset for a reason found after the freeze is reported as failed, not removed.

## 9. Estimated cost

- **Grid:** from the timing pilot, scaled to full horizons (BloodMNIST per-round rate corrected by `tri_all`'s rate in the root-20 grid): about 4,100 s per (cell, seed) for the 8 systems on BloodMNIST and 2,650 s on MNIST, so about 89 h (3.7 days) for the 3,040 jobs on vm3 with 4 processes.
- **Cost measurement:** 156 isolated runs of 30 rounds, one at a time: a few hours.

## 10. Record of decisions

- 2026-11-19: A1 (schedules counted in rounds scale with H above P1's 15-round reference), A2 (AdaAggRL random extractor, TD3 state 10 × 4 permuted), A3 (time against `fltrust` and `flame` as C2; logistic as the best case for the inversion cost), A4 (`adabfl` in the learned family), A5 (reference-selection bias declared), A6 (seeds 62–71 only for F4; 200–209 for R5); full grid, no dataset reduction; step parity; GRADF τ = 15.38 and ε = 77.43 on BloodMNIST; `tri_all@par` and `fltrust@par` inside the grid.
- 2026-11-21: machine vm3 (vm2 stopped on that day); L8 tested in the L3–L8 family; C2 as a ratio with CI95, no bound; cost runs with 1 thread per process; MNIST `tri_all` − `fltrust` descriptive with CI90; best learned defense against `fltrust` descriptive with CI95, no equivalence test.
