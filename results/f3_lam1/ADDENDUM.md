# Addendum to the F3 preregistration: memory ablation (`tri_all` with λ = 1)

**Status:** exploratory. Written and hashed on 2026-11-25, before any λ = 1 run on seeds 62–71 (the reproduction test below ran only λ = 2, plus one 5-round λ = 1 smoke run whose output is discarded). This addendum does not change the frozen configuration of `tri_all`, whatever the result, and it is outside every Holm family of F3 and F4.

## Question

Does the exclusion memory of `tri_all` (h += 1 when excluded, h −= 1 with a floor of 0 when included, weight 1/λ^h with λ = 2) contribute to its accuracy? With λ = 1 every weight is 1 regardless of h, so the memory has no effect and inclusion depends only on the current round's AND rule.

## What runs

- **System:** `tri_all_lam1` (`scripts/triage_grid.py`): identical to `tri_all` except `lam=1.0`. Root 100 and g₀ trained by epochs, as in F3 (native server, no step parity).
- **Grid:** the 19 cells of F3 × seeds 62–71 × 2 datasets = 380 jobs (`jobs.txt`), the exact `tri_all` job lines of F3 with the system and output directory renamed. BloodMNIST runs to round 300 (readings at H150, H250 and H300 come from the same job); MNIST to round 150. No per-client log, because F3 has none.
- **Machine and environment:** the PC, as F3, with `CUDA_VISIBLE_DEVICES=""` and `OMP_NUM_THREADS=2` per job, the environment of the F3 job scripts (`results/f3_confirmation/logs/jobs/*.sh`). Launched by `start.sh` (8 jobs in parallel), drained by `stop.sh`, resumed from checkpoints.
- **Reference:** the existing F3 `tri_all` outputs (`results/f3_confirmation/raw/*/tri_all/`), not rerun.

## Reproduction test (run before this addendum was frozen)

Six F3 `tri_all` jobs were rerun with the current code (HEAD b3b601cf plus the `tri_all_lam1` line), on the PC, in the F3 environment, for 40 rounds: BloodMNIST α 0.1 `trim_attack` seed 62, α 0.5 `label_flipping` seed 65, α 0.05 `sign_flipping` seed 70; MNIST α 0.5 `fltrust_aligned` seed 63, α 0.1 `gaussian_noise` seed 67, α 0.05 `krum_collusion` seed 71. All six match the F3 outputs bit for bit (max |Δ| = 0 over rounds 1–40; `repro/repro_check.txt`). The λ = 1 runs therefore pair with the F3 λ = 2 runs, differing only in λ.

## Analysis (`scripts/f3_lam1_analysis.py`, hashed below)

- **Contrast:** `tri_all` (λ = 2) − `tri_all_lam1` (λ = 1), paired by cell and seed; positive means the memory helps.
- **Unit of analysis:** as in F3, the mean over the 19 cells per seed, giving 10 pairs.
- **Test:** two-sided Wilcoxon signed-rank over the 10 per-seed differences (smallest attainable p = 0.002), and a t CI95. Two-sided because the direction is not known in advance.
- **Horizons:** BloodMNIST H250 primary, H150 and H300 secondary; MNIST H150.
- **Descriptive:** per cell, wins, ties and losses beyond 2 standard errors over seeds, without tests.
- **Reading:** a significant positive primary difference supports the claim that the memory contributes; a significant negative one, that it hurts; otherwise the memory is not shown to matter on this grid. No outcome changes the frozen configuration.

## Seed use

Seeds 62–71 were used by F3 and F4. This is their third use, an exploratory ablation after both confirmations, and no confirmatory claim rests on it.
