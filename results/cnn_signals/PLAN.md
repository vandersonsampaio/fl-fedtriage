# Plan: separability of the signals on the CNN (BloodMNIST)

**Written 2026-12-20, before the runs.** Development data; it confirms nothing.

**Question.** On the small CNN, which model-agnostic signal can be paired with the server cosine under the AND rule: the
distance to the coordinate-wise median (`neg_median_distance`, main candidate) or the cosine of a client's update to its
previous one (`temporal_cosine`, alternative)? The gradient-inversion score only exists for the logistic model.

**Runs.** `cos_bin` with every model-agnostic signal logged (`--log`; the signals do not change the trajectory), small CNN,
5 local epochs, BloodMNIST, 250 rounds, root of 100 samples, clients 0 and 1 Byzantine of 10, seeds 115-117. 22 cells per
seed: the 19 attack cells and the 3 attack-free ones. 66 jobs (`jobs.txt`). Seeds 115-117 were used before as development
seeds with the logistic model; no confirmation seed is used.

**Measure.** Mean per-round AUC (rounds >= 2) of each signal against `is_byz`, as in `scripts/signal_auc.py`, averaged over
alpha for each attack. 0.5 means no separation; below 0.5 the signal ranks the Byzantine clients as less suspicious.

**Rule.** Under AND a Byzantine client flagged by the cosine is still included when the second signal does not flag it, so
an inverted second signal undoes the cosine where the cosine works.

1. Reference attacks: those in which `server_cosine` has AUC >= 0.70.
2. A candidate is viable if its AUC is >= 0.50 in every reference attack.
3. Both viable: both go to development. One viable: only that one. None: no development runs; the design is revised first.

**Descriptive, outside the rule.** The AUCs by alpha; the fraction of Byzantine and of honest clients that each signal, the
AND and the OR would flag with the threshold b = 0.5; the same honest fraction without attack; the Spearman correlations.
These flags are computed on the trajectory of `cos_bin`, not on that of the combined rules.

**Environment.** VM, image `triage-c:1` (`results/p3_and_or_confirmation/env/`), vCPUs 2-7, 20 GB, 6 jobs in parallel, one
thread each, oneDNN on, no GPU. The launcher checks `CODE.sha256` and refuses to start on a mismatch. Failed jobs are
reported and rerun with the same seed; no seed is dropped.
