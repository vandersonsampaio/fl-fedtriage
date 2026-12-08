# Plan: how much the server learns from the updates it inverts (block E2)

**Status:** frozen on 2026-11-21, before the runs (hashes of this plan, the job list, the two scripts and the code in `PLAN.sha256`). Descriptive: no hypothesis is tested. Seeds 120–124 (development seeds reserved for scope analyses), not used by any other block.

**Question.** TRIAGE's server runs gradient inversion on every update to compute S_R. How much client-specific information does that give it, and how much does the same update give a curious server with no optimization at all?

**Measures** (`scripts/inversion_leakage.py`, FedAvg without attack, so all clients are honest and included; samples centered on the server-validation mean, so that "looking like an average image" does not count):
1. `sr_recon`: nearest-neighbor cosine of S_R's own reconstructions to the client's training data versus to the other clients' data (gap = own − other).
2. `prototype`: ΔW[:, k] / Δb[k], a weighted mean of the client's class-k samples in the logistic model, against the client's class-k mean versus the other clients' class-k mean.
3. `labels`: Spearman correlation between Δb[k] and the client's class proportions, and whether the absent classes are exactly those with Δb[k] < 0.

**Grid.** MNIST and BloodMNIST, α ∈ {0.5, 0.1, 0.05}, seeds 120–124, 150 rounds, checkpoints at rounds 1, 10, 50 and 150, 10 clients each: 30 runs (`jobs.txt`), each about as costly as one FedAvg run plus 40 inversions. Run on the PC (16 processes, 1 thread each); nothing here is compared with runs from another machine.

**Summary** (`scripts/analyze_inversion_leakage.py`, tested on synthetic data before the runs). For each dataset, α, checkpoint and measure, the client values are averaged within each run, then the mean and a CI95 with t over the 5 seeds are reported (`analysis/summary.csv`, `summary.txt`). The script stops if any run is missing. The reading is descriptive: a CI95 of `sr_recon` gap containing 0 means no client-specific signal in S_R's reconstructions at that point; the prototype gap and the label correlation state what a curious server gets with no optimization.

**Termination.** One run of the grid; runs that fail from an infrastructure error are rerun with the same command. Nothing in the measures or the summary is changed after the outputs are seen; any further measure is reported as post hoc.

**Smoke before the freeze (seed 120, 10 and 20 rounds; used only to test the code).** The label distribution leaks strongly (ρ between 0.35 and 0.87). S_R's reconstructions carry no client-specific information (gap ≈ 0). The class prototype shows a small client-specific signal only on BloodMNIST α = 0.05 (cosine gap +0.08 to +0.10).

**Scope.** Logistic model only. For the two E1 options kept on hold (frozen public backbone with a federated linear head; S_R on the CNN's last dense layer), the same measures apply to the features entering the linear layer rather than to images.
