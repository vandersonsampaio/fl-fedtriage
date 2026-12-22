# Addendum to the F3 preregistration: memory × rule interaction (`cos_bin` with λ = 1)

**Status:** exploratory. Written and hashed on 2026-11-26, before any `cos_bin_lam1` run on seeds 62–71 (the reproduction test below ran only `cos_bin` with λ = 2, plus one 5-round λ = 1 smoke run whose output is discarded). It follows the memory ablation of `tri_all` ([`results/f3_lam1/RESULT.md`](../f3_lam1/RESULT.md)). It does not change the frozen configuration of `tri_all`, whatever the result, and it is outside every Holm family of F3 and F4. **The ablation campaign on seeds 62–71 ends with this grid, whatever its result.**

## Question

Does the exclusion memory help `tri_all` more than it helps the best single signal of F3, `cos_bin`? The two factors of the 2 × 2 are the rule (the server cosine alone, `cos_bin`, against the AND of the inversion score S_R and the server cosine, `tri_all`) and the memory (λ = 2 against λ = 1). The rule factor therefore adds a signal as well as the AND; the claim it can support is "the memory helps more when S_R enters through the AND", not a statement about AND rules in general.

Expected direction, stated for transparency and not used in the test: block B1 found that `tri_all` includes about twice as many Byzantine clients as `cos_bin` and excludes far fewer honest ones, so the memory has more Byzantine clients to down-weight in `tri_all`, while in `cos_bin` it may repeatedly penalize the honest clients it wrongly excludes.

## What runs

- **System:** `cos_bin_lam1` (`scripts/triage_grid.py`): identical to `cos_bin` except `lam=1.0`. Root 100 and g₀ trained by epochs, as in F3.
- **Grid:** the 19 cells of F3 × seeds 62–71 × 2 datasets = 380 jobs (`jobs.txt`), the exact `cos_bin` job lines of F3 with the system and output directory renamed. BloodMNIST to round 300, MNIST to round 150. No per-client log, because F3 has none.
- **Machine and environment:** the PC, with `CUDA_VISIBLE_DEVICES=""` and `OMP_NUM_THREADS=2` per job (the F3 environment), 7 jobs in parallel (`start.sh`), drained by `stop.sh`, resumed from checkpoints.
- **Other arms, not rerun:** `tri_all` and `cos_bin` from `results/f3_confirmation`, `tri_all_lam1` from `results/f3_lam1`.

## Reproduction test (run before this addendum was frozen)

Six F3 `cos_bin` jobs were rerun with the current code for 40 rounds, on the PC, in the F3 environment: BloodMNIST α 0.5 `fltrust_aligned` seed 64, α 0.1 `gaussian_noise` seed 66, α 0.05 `label_flipping` seed 69; MNIST α 0.5 `fltrust_aligned` seed 68, α 0.1 `trim_attack` seed 62, α 0.05 `sign_flipping` seed 71. All six match F3 bit for bit (max |Δ| = 0 over rounds 1–40; `repro/repro_check.txt`).

## Analysis (`scripts/f3_cos_lam1_analysis.py`, hashed below)

- **Primary contrast (interaction):** per cell and seed, (`tri_all` − `tri_all_lam1`) − (`cos_bin` − `cos_bin_lam1`); positive means the memory helps `tri_all` more than `cos_bin`.
- **Unit of analysis:** the mean over the 19 cells per seed, 10 pairs.
- **Test:** two-sided Wilcoxon signed-rank over the 10 per-seed values (smallest attainable p = 0.002) and a t CI95.
- **Also reported, with the same test:** the two simple effects of the memory (`tri_all` λ 2 − λ 1, already reported in `f3_lam1`, and `cos_bin` λ 2 − λ 1) and the four arm means. A positive interaction driven by the memory hurting `cos_bin` is read differently from one driven by the memory helping `tri_all`, and the simple effects make the difference visible.
- **Horizons:** BloodMNIST H250 primary, H150 and H300 secondary; MNIST H150.
- **Sensitivity (descriptive):** the same contrasts without the cell `fltrust_aligned` α 0.5. In the development logs, the uniform-weight fallback of `cos_bin` (all weights 2^−h summing below 1e-8, so every client, Byzantine included, gets the same weight) fires in about 0.2% of BloodMNIST rounds, almost all in that cell. It exists only with λ = 2, so part of `cos_bin`'s memory effect there is an effect of the fallback threshold, not of the memory itself. F3 has no per-client log, so this cannot be measured directly.
- **Per cell (descriptive):** the interaction beyond 2 standard errors over seeds, without tests.
- **Reading:** a significant positive primary interaction supports "the memory helps more when S_R enters through the AND"; a significant negative one, the opposite; otherwise no interaction is shown on this grid. No outcome changes the frozen configuration.

## Seed use

Seeds 62–71 were used by F3, F4 and the `tri_all` memory ablation. This is their fourth and last use; no confirmatory claim rests on it.
