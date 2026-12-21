# Plan: development of AND and OR with the median distance on the CNN (BloodMNIST)

**Written 2026-12-20, before the runs.** Development data; it confirms nothing.

**Origin.** The signal check (`results/cnn_signals/`) kept only `neg_median_distance` as the second signal: its AUC was
at least 0.847 in the three reference attacks (krum_collusion, sign_flipping, trim_attack), while `temporal_cosine`
fell to 0.499 under sign_flipping.

**Question.** On the small CNN, with the server cosine and the median distance as the two signals, does memory help
the AND rule more than the OR rule, and is AND with memory not worse than the cosine alone?

**Runs.** Four arms, 2 x 2: `cos_dist_all` (AND, lambda 2), `cos_dist_all_lam1` (AND, lambda 1), `cos_dist_any` (OR,
lambda 2), `cos_dist_any_lam1` (OR, lambda 1); b = 0.5, uniform weights. Small CNN, 5 local epochs, BloodMNIST,
250 rounds, root of 100 samples, clients 0 and 1 Byzantine of 10, seeds 115-117, the same 22 cells as the signal
check (19 attack cells and 3 attack-free ones). `--instrument` (per-client log and per-round group measures; the
trajectory does not change). 264 jobs (`jobs.txt`). The reference `cos_bin` is the run of the signal check: same
code, cells and seeds, and its logging does not change the trajectory.

**Measure.** Accuracy at round 250, in p.p., per cell and seed. Unit: the mean over the 19 attack cells per seed.

**Gate** (point estimates over the 3 seeds, no test):

1. Interaction: I = (cos_dist_all - cos_dist_all_lam1) - (cos_dist_any - cos_dist_any_lam1); passes if its mean is
   above 0.
2. AND not worse than the cosine: cos_dist_all - cos_bin; passes if its mean is at least -1 p.p. (the margin of the
   earlier non-inferiority tests).

Both pass: the confirmation on new seeds is preregistered with this pair of signals, its hypotheses and margins fixed
before any of its runs. Either fails: no confirmation of that claim; the result is reported as a limit of the
composition on the CNN.

**Descriptive, outside the gate.** The per-seed values; the two simple memory effects; AND - OR at each lambda; the
mean accuracy of rounds 241-250; the per-attack contrasts; the attack-free cells (accuracy and honest exclusion); and,
from the instrumented logs, honest exclusion, Byzantine admission, fallback, ESS_H, P_B and S_B per arm.

**Environment.** VM, image `triage-c:1`, vCPUs 2-7, 20 GB, 6 jobs in parallel, one thread each, oneDNN on, no GPU.
The code is the one of the signal check (`CODE.sha256`, identical list and hashes); the launcher refuses to start on a
mismatch. Jobs run seed by seed. Failed jobs are reported and rerun with the same seed; no seed is dropped.
