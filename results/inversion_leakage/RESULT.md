# Result — how much the server learns from the updates it inverts (block E2)

**Date:** 2026-11-21. **Status: descriptive** (plan frozen before the runs, `PLAN.md`, hashes in `PLAN.sha256`, unchanged after the runs). 30/30 runs on the PC, 16 processes, from 15:02 to 15:11 BRT (longest run 549 s); log `run.log`, per-job logs in `logs/` (gitignored). A first launch did not start any job because of an error in the launcher script (outside the frozen files): every job exited at once without output; the grid was then launched again unchanged. Summary: `scripts/analyze_inversion_leakage.py`, output in `analysis/summary.csv` and `summary.txt` (mean over 5 seeds, CI95 with t, of the per-run mean over 10 clients). FedAvg without attack, logistic model, root 100.

## Main values (round 150; CI95 over seeds)

| Dataset | α | `sr_recon` gap (own − other) | prototype gap | label ρ (Δb vs class proportions) |
|---|---|---|---|---|
| MNIST | 0.5 | −0.009 [−0.024; +0.005] | −0.022 [−0.023; −0.022] | 0.917 [0.916; 0.918] |
| | 0.1 | +0.011 [+0.002; +0.019] | −0.020 [−0.020; −0.019] | 0.767 [0.762; 0.771] |
| | 0.05 | −0.004 [−0.010; +0.002] | −0.051 [−0.052; −0.050] | 0.756 [0.753; 0.760] |
| BloodMNIST | 0.5 | −0.005 [−0.020; +0.010] | +0.011 [+0.001; +0.020] | 0.732 [0.716; 0.749] |
| | 0.1 | −0.058 [−0.073; −0.044] | +0.047 [+0.035; +0.058] | 0.863 [0.856; 0.869] |
| | 0.05 | −0.082 [−0.106; −0.058] | +0.161 [+0.150; +0.173] | 0.722 [0.710; 0.733] |

Rounds 1, 10 and 50 are in `analysis/summary.txt`.

## Reading

- **S_R's own reconstructions carry no client-specific information.** The gap between their nearest-neighbor cosine to the client's own data and to other clients' data is within ±0.02 on MNIST at every checkpoint, and negative on BloodMNIST at α ≤ 0.1 (−0.03 to −0.08): the reconstructions look more like other clients' data than the client's own. The optimization that computes S_R does not, by itself, reconstruct the client's samples in this setting.
- **The update itself leaks the label distribution, with no optimization.** Δb is correlated with the client's class proportions (ρ 0.73–0.92 at round 150, 0.19–0.96 over the checkpoints). This is a property of the logistic update that any server running FedAvg also sees, not something the inversion adds. The sign of Δb does not identify the absent classes exactly (exact in at most 42% of clients that lack some class), so the leak is about proportions, not a clean presence/absence list.
- **The class prototype ΔW[:, k] / Δb[k] leaks a client-specific signal only on BloodMNIST with skewed data**, and it grows with training: +0.16 cosine at α = 0.05 and +0.05 at α = 0.1 at round 150. On MNIST it is slightly negative at every α. Like the label leak, this needs no optimization and is available to any curious server.
- **For the thesis:** the inversion that TRIAGE runs on the server does not add leakage beyond what the logistic update already exposes to a FedAvg server; the privacy discussion should state the label-distribution and prototype leaks as properties of sharing logistic updates in clear. Scope: logistic model only. For the two E1 options on hold, the same measures apply to the features entering the linear layer.
