# Addendum to the F3 preregistration: signal combination × memory (campaign A of P3)

**Status:** exploratory. Written and hashed on 2026-11-28, before any run of `sr_bin_lam1`, `tri_any` or `tri_any_lam1` on seeds 62–71 (the reproduction test below ran 40-round jobs only, on the same seeds, and its outputs stay in `repro/`). It does not change the frozen configuration of `tri_all`, whatever the result, and it is outside every Holm family of F3, F4 and of the P3 confirmation (`results/p3_confirmation/PREREGISTRATION.md`, frozen together with this addendum, before any run of either).

**Deviation, declared:** [`results/f3_cos_lam1/ADDENDUM.md`](../f3_cos_lam1/ADDENDUM.md) stated that its grid was the fourth and last use of seeds 62–71 and that the ablation campaign on them ended there. This addendum reuses them a fifth time, by the author's decision, so that the two new rules pair cell by cell with the four arms already run. Nothing in it is confirmatory; the only confirmatory claim of P3 rests on the unused seeds 83–92 of the confirmation, whose hypothesis was fixed from `f3_cos_lam1` before any run of this grid.

## Question

How do the logic that combines the two signals and the exclusion memory shape accuracy? Four inclusion rules × two values of λ, on the F3 grid:

| rule | λ = 2 | λ = 1 (memory off) |
|---|---|---|
| server cosine alone | `cos_bin` (F3) | `cos_bin_lam1` (`f3_cos_lam1`) |
| inversion score S_R alone | `sr_bin` (F3) | **`sr_bin_lam1`** (new) |
| AND: excluded only when both signals flag (TRIAGE) | `tri_all` (F3) | `tri_all_lam1` (`f3_lam1`) |
| OR: excluded when either signal flags | **`tri_any`** (new) | **`tri_any_lam1`** (new) |

"AND" and "OR" name how the two exclusion flags combine (`combine="all"` and `combine="any"` in `TriageRule`): the AND rule is the more inclusive one, the OR rule the more exclusive. Every new arm uses binary flags with b = 0.5, uniform weights and the memory of `tri_all` (h += 1 when excluded, h −= 1 with floor 0 otherwise, weight 1/λ^h, uniform fallback when all weights fall below 1e-8); only the rule and λ change.

## What runs

- **Grid:** the 19 cells of F3 × seeds 62–71 × 2 datasets × 3 new systems = 1,140 jobs, the F3 job lines with the system and output directory renamed and `--instrument` added. BloodMNIST to round 300 (readings at H150, H250 and H300 from the same job), MNIST to round 150. Root 100 and g₀ trained by epochs, as in F3 (native server).
- **Instrumentation** (`--instrument`, `src/triage/learner.py`): the per-client log of the rule's own signals (raw, normalized, threshold, flag), the decision, the counter h, the weight before normalization and the weight applied (uniform on fallback rounds), the update norm and the Byzantine flag; and, per round, `group_measures`: weight mass of the Byzantine and honest clients M = Σ_group w / Σ w, effective contributions G = Σ_group w·Δ / Σ w (G_byz + G_hon is the applied update), their norms and their cosines with the root direction (the server update on the root, computed with the RNG state saved and restored when the rule does not already compute it; NaN when G or the root is the null vector, e.g. a group with no weight), the rates of honest clients excluded and Byzantine clients included, the fallback flag and the accuracy. Masses and contributions use the weights actually applied, after fallback. The instrumentation does not use randomness or change the aggregation (reproduction test below).
- **Machine and environment:** the PC, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=2` per job, one queue with the confirmation (`results/p3_queue/`: confirmation jobs first, then these), 8 jobs in parallel, drained by `stop.sh` and resumed from checkpoints by `start.sh`.
- **Other arms, not rerun:** as in the table; the old arms have no per-client log, so the mechanistic measures exist only for the three new arms here and the four arms of the confirmation.

## Reproduction test (run before this addendum was frozen)

Instrumented 40-round jobs with the current code, on the PC, in the F3 environment, compared with the existing outputs over rounds 1–40: BloodMNIST `tri_all` α 0.1 `trim_attack` seed 62, `sr_bin` α 0.5 `label_flipping` seed 65, `cos_bin_lam1` α 0.05 `sign_flipping` seed 70; MNIST `tri_all_lam1` α 0.5 `fltrust_aligned` seed 63, `sr_bin` α 0.1 `gaussian_noise` seed 67, `cos_bin` α 0.05 `krum_collusion` seed 71; and the two new λ = 1 systems run with and without `--instrument` (BloodMNIST `sr_bin_lam1` α 0.1 `gaussian_noise` seed 64, MNIST `tri_any_lam1` α 0.5 `sign_flipping` seed 66). All eight match bit for bit (max |Δ| = 0 over rounds 1–40), and the instrumented and uninstrumented runs of the new systems take the same time per round (×1.00 and ×0.99). The MNIST `tri_any_lam1` job, interrupted after round 15 and resumed from its checkpoint, gives accuracies, per-client log and per-round measures identical to the uninterrupted run (`repro/repro_check.txt`).

## Analysis (`scripts/p3_mechanisms_analysis.py` and `scripts/p3_mechanism_logs.py`, hashed below)

- **Contrasts,** per cell and seed, in p.p., then the mean over the 19 cells per seed (10 pairs): every pair of rules at fixed λ (in particular each single signal against AND and against OR, and AND against OR); the memory effect of each rule, A(rule, 2) − A(rule, 1); and the difference of memory effects between every pair of rules.
- **Test:** two-sided Wilcoxon signed-rank over the 10 per-seed values (smallest attainable p = 0.002) and a t CI95, without multiplicity correction; every contrast is reported, whatever its sign or p.
- **Horizons:** BloodMNIST H250 primary, H150 and H300 secondary; MNIST H150.
- **Per cell (descriptive):** each contrast beyond 2 standard errors over seeds, by attack and α, without tests and without assuming monotonicity in α.
- **Mechanism (descriptive, new arms only):** per dataset, system, α and attack, the honest-exclusion and Byzantine-admission rates, the Byzantine weight mass, the Byzantine contribution norm relative to the applied update, the cosines with the root and the fallback rate, over all rounds and over the last 50. Associations between trajectories are not read as causal.
- **Reading:** exploratory throughout; differences are reported in p.p. with CI and p, and no outcome changes the frozen configuration or the confirmatory hypothesis.

## Seed use

Seeds 62–71 were used by F3, F4, the `tri_all` memory ablation and the `cos_bin` memory ablation; this is their fifth use (see the deviation above). No confirmatory claim rests on it.
