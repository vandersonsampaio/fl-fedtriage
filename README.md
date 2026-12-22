# fl-fedtriage — TRIAGE: Threshold-based Robust Inclusion via Agreement of Gradient Evidence

TRIAGE is a research project on **Byzantine-robust aggregation for Federated Learning (FL)**, with a focus on medical data. Its starting point is a negative result. An audit of adaptive, RL-based defenses found that their performance comes from a fixed, per-client filtering skeleton, not from learning. TRIAGE builds on that skeleton directly, without RL:

- a **per-client inclusion decision** (include or exclude), instead of soft weighting or the choice of one aggregation rule per round;
- a **threshold** as the main design parameter;
- **agreement between independent pieces of gradient evidence** as the signal.

> **Status:** confirmed on unused seeds. On seeds 62–71, under the frozen preregistration, `tri_all` beats the best single signal (+3.4 p.p.), FLTrust (+2.7) and FLAME (+6.9) on BloodMNIST, all significant after Holm, and is not inferior to the best single signal on MNIST (+0.9). See [`results/f3_confirmation/RESULT.md`](results/f3_confirmation/RESULT.md) (TRIAGE is the thesis' GRADF-v2).
>
> **Against learned defenses (F4, seeds 62–71, frozen preregistration, server step parity on every system):** `tri_all` beats the best learned defense (FedStrategist) by +5.66 p.p. on BloodMNIST (10/10 seeds) and is not inferior to it on MNIST (AdaAggRL, +3.23); it also beats each of GRADF, FedStrategist, AdaAggRL, TARS and AdaBFL, and FLTrust under parity (+9.96), all significant after Holm. Its server time per round is lower than AdaAggRL's on both datasets, but about 50× FLTrust's on BloodMNIST and 23× on MNIST, almost all of it from the inversion score ([`results/f4_learned/RESULT.md`](results/f4_learned/RESULT.md)).
>
> **Mechanism (descriptive, development seeds):** the gain comes from excluding fewer honest clients, not from catching more attackers. By the rule fixed before the runs, the claim is "agreement as protection against false positives" ([`results/inclusion_mechanism/RESULT.md`](results/inclusion_mechanism/RESULT.md)). **Late collapse (D1, 500 rounds):** only one cell breaks, sign flipping at α = 0.05 (−25 p.p. on 5/5 seeds); by the frozen rule it is not attributed to the AND rule, and `tri_all` keeps +2.3 p.p. over `cos_bin` at round 500 ([`results/horizon500/RESULT.md`](results/horizon500/RESULT.md)). **D2 (exploratory):** capping only included norms above 3 × their median removes that collapse (drop 1–2 p.p. instead of 25, 5/5 seeds) at no measurable cost (+0.64 p.p. on BloodMNIST at H = 250, +0.48 on MNIST) ([`results/tri_all_sc/RESULT.md`](results/tri_all_sc/RESULT.md)).

- [Background: what the fl-gradf audit established](#background-what-the-fl-gradf-audit-established)
- [Confirmation results](#confirmation-results)
- [Mechanism of the gain](#mechanism-of-the-gain)
- [Development results](#development-results)
- [Provenance](#provenance)
- [Contents](#contents)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)

---

## Background: what the fl-gradf audit established

All results below are pre-registered and documented in [fl-gradf `results/`](https://github.com/vandersonsampaio/fl-gradf/tree/experiments-2.0.0/results), with seeds, commands and frozen hashes.

| Finding | Source in fl-gradf |
|---|---|
| No learned component beats the best equivalent fixed alternative. There is room to adapt (positive out-of-sample headroom on CIFAR-10), and what fills it is granularity, hardening layers and the action set: GRADF's gain over the simple rules comes from its layers, and FedStrategist's gain on CIFAR-10 comes from its 7-action set, tying the best fixed rule among the same 7 actions. The first version of P1 read this as "discrete selection does not beat random, continuous weighting captures the headroom"; the revised P1 (CIFAR-10, FLTrust step parity) does not keep that reading | P1, tags [`p1.0.0`](https://github.com/vandersonsampaio/fl-gradf/tree/p1.0.0) (first version), `p1.2.0-cifar10` and `p1.2.0-mnist` (revised) |
| Removing AdaAggRL's TD3 does not hurt, and slightly improves accuracy; S_R alone is as good as the full signal set | `results/frente1_ablacao_adaaggrl/` |
| In the official AdaAggRL code, TD3 is equivalent to a fixed action, on MNIST and on BloodMNIST; the policy does not move from its initialization | `results/b21_replicacao_oficial/`, `results/b31_medmnist_oficial/` |
| No TD3 configuration (steelman) beats the fixed action | `results/b23_steelman_oficial/`, `results/b23b_steelman_normalizado/` |
| A binary mask is as good as or better than soft weighting; memory does not help on average; **the threshold has the largest effect**; S_R and `cos_server` are complementary | `results/b26_decomposicao/`, `results/a0_analises/` |
| The threshold is causal, but no constant beats the center (MNIST and BloodMNIST under EB) | `results/b24r_limiar_oficial/`, `results/b33_limiar_bloodmnist/` |
| On BloodMNIST, the published mechanism runs in a degraded, periodic-reset regime (~31% accuracy under attack) | `results/b31_medmnist_oficial/`, `results/b33_limiar_bloodmnist/` |

In short: the useful part of adaptive defense is **which clients enter the aggregate, and by what threshold**. TRIAGE asks whether making that decision explicit, from agreement between complementary signals, gives a defense that is simpler, auditable and at least as strong.

---

## Confirmation results

Same setting as below, on seeds 62–71, which were never used in development. The analysis is the preregistered one ([`PREREGISTRATION.md`](results/f3_confirmation/PREREGISTRATION.md)): one-sided Wilcoxon over the 10 per-seed means, with Holm per family of hypotheses.

| `tri_all` against | BloodMNIST, H = 250 | MNIST, H = 150 |
|---|---:|---:|
| best single signal | **+3.36** (10/10 seeds, p<sub>Holm</sub> = 0.003) | +0.92, non-inferior at a 1 p.p. margin |
| FLTrust | **+2.74** (9/10, p<sub>Holm</sub> = 0.003) | +1.36 |
| FLAME | **+6.89** (10/10, p<sub>Holm</sub> = 0.003) | +3.47 |
| honest-only oracle | −1.18 | −1.30 |

With a 20-sample root, `tri_all` still beats the best single signal on that root (+5.73), FLTrust (+2.07) and FLAME (+4.57) on BloodMNIST, all significant after Holm. The limitations below were seen again on the confirmation seeds.

**Caveat on FLTrust.** The confirmation used FLTrust with the server update trained by epochs, not with the clients' number of steps. A screen on seeds 72–76 reran FLTrust with step parity ([`results/fltrust_parity/RESULT.md`](results/fltrust_parity/RESULT.md)). By its frozen rule, the claims against FLTrust are not at risk on BloodMNIST at either root. The screen is one-sided, though: `tri_all` and the cosine signals also read the server update's direction. Measured under parity on seeds 72–76 at root 100 ([`results/tri_all_step_parity/RESULT.md`](results/tri_all_step_parity/RESULT.md)), neither side is at risk by the plan's rule: `tri_all` barely moves (−0.02 p.p. on BloodMNIST at H = 250), the cosine-only systems lose about 1.6 p.p., and `tri_all`'s margin over the best single signal goes from +2.76 to +4.31 p.p. (CI95 +2.64 to +5.98); on MNIST, `tri_all@par` − `cos_bin@par` = +1.41 (CI90 +0.38 to +2.45). At root 20 ([`results/tri_all_root20/RESULT.md`](results/tri_all_root20/RESULT.md)), neither side is at risk either: `tri_all@par` − best single signal under parity = +6.72 p.p. on BloodMNIST at H = 250 (CI95 +2.47 to +10.97; native +7.31), and `tri_all@par` − `cos_bin@par` = +3.97 on MNIST (CI90 +2.77 to +5.16); parity moves `tri_all` by less than 0.4 p.p. at either root. Both plans were written before their runs.

**Learned defenses (F4).** On the same seeds, in a separate frozen grid run on one machine, with server step parity for every system and `tri_all` rerun under parity ([`PREREGISTRATION.md`](results/f4_learned/PREREGISTRATION.md), [`RESULT.md`](results/f4_learned/RESULT.md)). Pretraining of GRADF and FedStrategist knows the attack of the cell, an advantage given to the baselines; a pretraining bug on BloodMNIST label flipping was fixed and the 60 affected jobs rerun before any accuracy was read (Addendum 1).

| `tri_all@par` against | BloodMNIST, H = 250 | MNIST, H = 150 |
|---|---:|---:|
| best learned defense | **+5.66** vs FedStrategist (10/10, p = 0.001) | +3.23 vs AdaAggRL, non-inferior at a 1 p.p. margin |
| GRADF | **+6.21** (10/10) | — |
| AdaAggRL | **+6.95** (9/10) | — |
| TARS | **+7.19** (10/10) | — |
| AdaBFL | **+15.33** (10/10) | — |
| FLTrust (parity) | **+9.96** (10/10) | +2.95 (descriptive) |

The BloodMNIST comparisons with GRADF, AdaAggRL, TARS, AdaBFL and FLTrust form one Holm family (p<sub>Holm</sub> = 0.006 for each). FedStrategist itself beats FLTrust on BloodMNIST (+4.31, CI95 +1.40 to +7.21), so a learned defense does beat the strongest fixed rule there, and `tri_all` beats both; on MNIST, AdaAggRL and FLTrust do not differ. Per cell, `tri_all` loses to FedStrategist on `fltrust_aligned` at α = 0.5 at every horizon and on sign flipping at α = 0.05 at H = 300 (the late collapse below). Server cost per round (isolated, one thread): `tri_all` 1.96 s on BloodMNIST and 1.88 s on MNIST, against 2.43 and 2.29 s for AdaAggRL (faster on both, p = 0.016 each) and 0.04 and 0.08 s for FLTrust.

**Memory ablation (exploratory).** On the F3 grid and machine, `tri_all` was rerun with λ = 1 (no memory), paired bit for bit with the F3 runs ([`ADDENDUM.md`](results/f3_lam1/ADDENDUM.md), written before the runs; [`RESULT.md`](results/f3_lam1/RESULT.md)). The memory helps on both datasets: λ = 2 − λ = 1 = **+4.29 p.p.** on BloodMNIST at H = 250 (CI95 +3.87 to +4.72) and **+2.96** on MNIST at H = 150 (CI95 +2.41 to +3.50), 10/10 seeds at every horizon (two-sided Wilcoxon p = 0.002). Most of the gain is under Gaussian noise (+14 to +25 p.p. per cell on BloodMNIST); λ = 1 is better only in three BloodMNIST α = 0.5 cells, by at most 2.5 p.p. and never at H = 250. This differs from the fl-gradf decomposition above, where memory did not help on average on the AdaAggRL skeleton.

**Memory × rule interaction (exploratory, last use of seeds 62–71).** `cos_bin` was also rerun with λ = 1, paired bit for bit with F3, closing a 2 × 2 of rule (server cosine alone or AND with S_R) by memory ([`ADDENDUM.md`](results/f3_cos_lam1/ADDENDUM.md), written before the runs; [`RESULT.md`](results/f3_cos_lam1/RESULT.md)). The memory helps both rules but helps `tri_all` about twice as much: interaction (`tri_all` λ 2 − λ 1) − (`cos_bin` λ 2 − λ 1) = **+2.12 p.p.** on BloodMNIST at H = 250 (CI95 +1.07 to +3.16, 10/10 seeds, p = 0.002) and **+1.50** on MNIST (CI95 +0.55 to +2.45, 9/10, p = 0.010); the memory alone adds +2.18 and +1.46 to `cos_bin`. The interaction holds without the cell where `cos_bin`'s uniform-weight fallback is concentrated, and no cell favors `cos_bin`. The two design choices compound: the AND admits more Byzantine updates in exchange for keeping honest ones, and the memory recovers part of that cost.

**Confirmation of the interaction (P3, confirmatory).** The 2 × 2 above was rerun on the unused seeds 83–92 under a preregistration frozen with hashes before any run ([`PREREGISTRATION.md`](results/p3_confirmation/PREREGISTRATION.md); [`RESULT.md`](results/p3_confirmation/RESULT.md)); one-sided Wilcoxon, Holm over the two datasets. The interaction is **confirmed on BloodMNIST**: +3.07 p.p. at H = 250 (CI95 +1.77 to +4.37, 10/10 seeds, Holm p = 0.002). It is **not confirmed on MNIST**: +0.68 at H = 150 (CI95 −0.42 to +1.79, 7/10, Holm p = 0.16), where the Gaussian-noise cells that carry the effect on BloodMNIST go the other way. Per-client logs now measure the mechanism assumed above: `tri_all` admits about twice as many Byzantine updates as `cos_bin` and excludes about one sixth as many honest ones, and on BloodMNIST the memory removes about a third of its Byzantine weight while leaving that of `cos_bin` unchanged.

**Signal combination × memory (P3, exploratory, fifth use of seeds 62–71, a declared deviation).** Three more arms (`sr_bin` with λ = 1, and the OR rule, which excludes a client when either signal flags it, with λ = 2 and λ = 1) complete a 4 × 2 of rule by memory on the F3 grid ([`ADDENDUM.md`](results/p3_mechanisms/ADDENDUM.md); [`RESULT.md`](results/p3_mechanisms/RESULT.md)). `tri_all` (AND with memory) is the best of the eight arms on both datasets. The memory helps AND the most (+4.29 and +2.96 p.p.), `cos_bin` less, `sr_bin` not at all, and hurts OR (−3.66 on BloodMNIST at H = 250). The edge of AND over OR (+7.72 and +1.46 with memory) exists only with the memory: without it the two tie on BloodMNIST and OR is better on MNIST (−2.14).

**Mechanistic follow-up (P3, descriptive).** From the instrumented logs of both campaigns, without new runs ([`RESULT_FINAL.md`](results/p3_final/RESULT_FINAL.md)). The confirmed BloodMNIST interaction is mostly a Gaussian-noise effect: its three cells contribute +2.21 of the +3.07 p.p., and without them the interaction is +1.02 p.p. (CI95 −0.56 to +2.61). Where the memory helps (AND, cosine), it lowers the Byzantine share of the aggregated update by more than it lowers the Byzantine weight mass, and that fall tracks the accuracy gain across cells. Under OR the memory concentrates the honest weight (about one effective client out of four) in every cell alike, which does not account for where it loses accuracy; that loss is not explained by the logged measures.

---

## Mechanism of the gain

Block B1, descriptive, seeds 72–76. `tri_all`, `cos_bin`, `cosserver_only` and `sr_bin` were run with per-client logs (760 jobs). Rates are over all rounds and cells. FN = Byzantine clients included; FP = honest clients excluded.

| BloodMNIST | `tri_all` | `cos_bin` | `cosserver_only` | `sr_bin` |
|---|---:|---:|---:|---:|
| FN | 0.534 | 0.262 | 0.255 | 0.426 |
| FP | **0.072** | 0.438 | 0.429 | 0.222 |

- Against the best single signal, 97% of the gross flows in `tri_all`'s favor are honest clients it keeps and the signal drops. The rule fixed before the runs therefore reads "agreement as protection against false positives". MNIST shows the same pattern (0.953).
- `tri_all` lets in more Byzantine clients than any single signal. The counts are not weighted by effect on the model, and how much harm those clients do was not measured.
- In this grid, `tri_all` − best single signal on BloodMNIST is +2.76 p.p. at H = 250 (CI95 +1.46; +4.07). At H = 300 and on MNIST, the gain is not shown to be above zero.
- The outcome is close to structural: with exclusion only when both signals flag, `tri_all` includes every client that either signal alone would include on the same update.
- The pattern holds under server step parity (root 100): `tri_all` FN 0.453 and FP 0.068 on BloodMNIST, against 0.220 and 0.422 for `cos_bin` ([`results/tri_all_step_parity/RESULT.md`](results/tri_all_step_parity/RESULT.md)).

---

## Development results

Logistic model, 10 clients (0 and 1 Byzantine), 19 attack cells, development seeds 72–76. Differences are in p.p., paired by cell and seed. BloodMNIST is reported at H = 250, where the curves level off, and MNIST at H = 150.

| `tri_all` against | BloodMNIST | MNIST | source |
|---|---:|---:|---|
| best single signal | +3.62 (5/5 seeds) | +0.65 | `results/horizon300/`, `results/f2_agreement/` |
| FLTrust | +5.37 (5/5) | +0.97 | `results/horizon300/`, `results/f2_agreement/` |
| FLAME | +6.00 (5/5) | +3.28 (5/5) | `results/flame/` |
| honest-only oracle | −1.72 | — | `results/horizon300/` |

The BloodMNIST result also holds on seeds 77–81 at H = 150 (`results/bloodmnist_reference/`). The frozen configuration is:
- exclusion only when both the inversion score and the server cosine flag the client;
- threshold b = 0.5;
- uniform weights;
- no second stage.

**Known limitations:**
- No variant stops a trigger backdoor (`results/backdoor/`).
- `tri_all` loses on label flipping on MNIST.
- It collapses late on sign flipping at α = 0.05, after round 200 on BloodMNIST, because it has no scale control (`results/collapse_diag/`, `results/clipping_h300/`). Up to 500 rounds it is the only cell that breaks: all five seeds end near 0.40, with the two Byzantine clients included in almost every round and their norm growing to about 7× the honest mean; `low_mag_backdoor` at α = 0.1 drifts down slowly (−3.6 p.p.) (`results/horizon500/`). A cap on included norms above 3 × their median removes this collapse without cost on seeds 72–76 (`results/tri_all_sc/`, exploratory).
- It needs a representative root of about 20 samples or more (`results/root_cost/`).

The `RESULT.md` in each folder has the commands and the full tables.

---

## Provenance

This repository was created from **[fl-gradf](https://github.com/vandersonsampaio/fl-gradf) at tag `experiments-2.0.0` (commit `9f39371`)**, with a fresh git history.

- **fl-gradf remains the reference** for GRADF v1, the P1 paper (tag `p1.0.0`) and the AdaAggRL audit. Its pre-registrations, results and frozen hashes are not copied here; they can only be verified against fl-gradf's history.
- Only versioned files were imported, and only what the framework needs to run or what TRIAGE builds on (see [Contents](#contents)).
- The imported code is unchanged except for the determinism fix (see below), the `README` files, `.gitignore`, `external/.gitignore`, `config/config.yaml` and `setup.py`. Some docstrings still mention fl-gradf result folders (e.g. `results/b26_decomposicao/`); those refer to fl-gradf.
- **Determinism:** every seeded learner now seeds Python, NumPy and TensorFlow/Keras at construction, and GRADF v1's DQN no longer feeds the measured round time into its state (restorable with `FEDTRIAGE_GRADF_LATENCY=wallclock`). The same seed gives exactly the same run for all 13 baselines (`scripts/determinism_check.py`, `results/determinism/`). Numbers of systems that were non-deterministic in fl-gradf (all except the AdaAggRL-based ones) therefore do not reproduce fl-gradf's exactly.
- Removed after the import, as not needed for TRIAGE: GRADF v1's own experiments (`exp1_cnn_scale`, `exp2`, `exp3`, `exp5`–`exp8`, `runner`) and the MIMIC-III tooling (`data/download_mimic.py`, `data/merge_mimic_tables.py`, `src/utils/hospital_splitter.py`); the thesis replaced MIMIC with eICU-CRD. They remain in fl-gradf.

---

## Contents

| Part | What it is | Origin in fl-gradf |
|---|---|---|
| `src/` | FL framework (NumPy logistic model and Keras CNN), 11+ attacks, 7 aggregation rules (FedAvg, FLTrust, Median, Trimmed Mean, Krum, Clustering, FedProx), detectors, and reproductions of GRADF, TARS, AdaBFL, FedStrategist and AdaAggRL. These are the baselines; `src/experiments/` keeps `exp1`, `exp4`, `exp9` and `exp10`, which they depend on | `src/` (architecture in [`src/README.md`](src/README.md)) |
| `scripts/frente1_ablacao_adaaggrl.py` | AdaAggRL without RL: fixed action, `sr_only`, `cos_server`, `cos_median` variants. **The closest prototype of TRIAGE's signals** | Front 1 ablation |
| `scripts/b26_decomposicao.py` | Decomposition of the AdaAggRL skeleton: memory, binary mask vs. soft weighting, signal combination | B2.6 |
| `scripts/passo2_oficial/` | Harness for the **official AdaAggRL code** (unedited, commit `27b9c18`): runner, fixed/TD3 conditions, reset logging, BloodMNIST adaptation (`bloodmnist_shim.py`, extractor training) | Step 2, B2.1, B3.x |
| `scripts/pretrain_adaaggrl_extractor.py`, `results/models/` | Pretrained MNIST extractor used by the in-house AdaAggRL | P1 |
| `results/tables/` | P1 reference tables read by the prototypes: the fixed-rule grid (`exp9_…_ALL_root100_raw.csv`) and AdaAggRL per seed (`exp10_…_variantb_full_seed*_raw.csv`) | P1 |
| `scripts/launch_grid.sh` | Runs a grid of jobs (one command per line) in its own process group, on CPU unless `GPU=1`, with per-job logs in `results/<experiment>/logs/`; `--window` adds the execution window | new |
| `scripts/janela_execucao.sh` | Optional execution window: suspends a grid's process group on weekdays 7h–18h and resumes it afterwards; log in `results/<experiment>/logs/window.log` | audit |
| `data/` | Download and partitioning of MNIST/CIFAR-10 (IID and Dirichlet non-IID) | `data/download_datasets.py` |
| `data/prepare_bloodmnist.py`, `scripts/bloodmnist_sanity.py`, `results/bloodmnist_sanity/`, `results/bloodmnist_ceiling/` | BloodMNIST partitions in the MNIST layout, the FedAvg sanity check and the no-attack ceilings at H = 150 (logistic and CNN) | new |
| `src/triage/`, `scripts/triage_parity.py`, `results/triage_parity/` | TRIAGE building blocks and their parity with the AdaAggRL-skeleton variants of fl-gradf | new |
| `scripts/triage_grid.py`, `scripts/triage_compare.py`, `scripts/signal_auc.py` | Grid runner (rules, ceilings, TRIAGE configurations; per-client logs), paired comparison with the references, and per-attack AUC of each signal | new |
| `results/c0b_reference/`, `results/grid_parity_c0b/` | fl-gradf's C0b tables (MNIST, H = 150, seeds 72–81) and their parity with `triage_grid.py` | new |
| `scripts/determinism_check.py`, `scripts/parity_fl_gradf.py`, `results/determinism/` | Same-seed determinism check for all baselines and parity with fl-gradf | new |
| `results/signal_auc/`, `results/f2_agreement/`, `results/f2_mad/`, `results/bloodmnist_reference/`, `results/root_cost/`, `results/backdoor/`, `results/clipping/`, `results/clipping_h300/`, `results/horizon300/`, `results/collapse_diag/`, `results/flame/`, `results/ablation_h300/` | Development experiments on seeds 72–81, each with a `RESULT.md`; `results/flame_h300/` and `results/ablation/` hold raw outputs documented in `results/flame/` and `results/ablation_h300/` | new |
| `scripts/triage_confirm.py`, `results/f3_confirmation/` | Frozen preregistration of the confirmation on seeds 62–71 (`PREREGISTRATION.md`, `PREREGISTRATION.sha256`), its raw outputs, the preregistered tests and `RESULT.md` | new |
| `results/fltrust_parity/` | FLTrust with step parity (`server_steps`) on seeds 72–76: a screen of the confirmation's claims against FLTrust (`ADDENDUM.md`, `RESULT.md`) | new |
| `scripts/inclusion_diag.py`, `scripts/analyze_inclusion_mechanism.py`, `results/inclusion_mechanism/` | Inclusion log and mechanism of `tri_all` (B1): FN/FP rates, norm ratio, and the decomposition of the gain under the rule in `PLAN.md` | new |
| `results/horizon500/` | Late collapse up to 500 rounds on BloodMNIST (D1): `tri_all`, `cos_bin` and the no-attack ceiling. `PLAN.md` was written before the runs; the result is in `RESULT.md` | new |
| `results/tri_all_step_parity/` | `tri_all`, `cos_bin` and `cosserver_only` under FLTrust step parity (root 100, seeds 72–76). `PLAN.md` was written before the runs; `RESULT.md`: not at risk on either side | new |
| `results/tri_all_root20/` | The same three systems at root 20, native and under step parity (seeds 72–76). `PLAN.md` was written before the runs (queue change in `AMENDMENT.md`); `RESULT.md`: not at risk on either side | new |
| `results/tri_all_sc/` | Block D2: `tri_all` with a cap only on included norms above 3 × their median (seeds 72–76). `PLAN.md` was written before the runs; `RESULT.md`: passes all three conditions (the late collapse goes away, Δ +0.64 p.p. on BloodMNIST at H = 250 and +0.48 on MNIST, no new collapse); exploratory, `tri_all` unchanged | new |
| `scripts/f3_lam1_analysis.py`, `results/f3_lam1/` | Memory ablation on the F3 grid: `tri_all` with λ = 1 on seeds 62–71, paired with the F3 runs. `ADDENDUM.md` was written before the runs; `RESULT.md`: the memory helps on both datasets | new |
| `scripts/f3_cos_lam1_analysis.py`, `results/f3_cos_lam1/` | Memory × rule interaction on the F3 grid: `cos_bin` with λ = 1 on seeds 62–71, a 2 × 2 with `tri_all` and its λ = 1 ablation. `ADDENDUM.md` was written before the runs; `RESULT.md`: the memory helps `tri_all` about twice as much as `cos_bin` | new |
| `scripts/p3_confirmation_analysis.py`, `results/p3_confirmation/` | P3 confirmation of the memory × rule interaction on unused seeds 83–92 (1,520 instrumented jobs). `PREREGISTRATION.md` was frozen with hashes before the runs; `RESULT.md`: confirmed on BloodMNIST, not on MNIST | new |
| `scripts/p3_mechanisms_analysis.py`, `scripts/p3_mechanism_logs.py`, `results/p3_mechanisms/` | P3 signal combination × memory on the F3 grid (`sr_bin_lam1`, `tri_any`, `tri_any_lam1`, seeds 62–71, 1,140 instrumented jobs). `ADDENDUM.md` was frozen with hashes before the runs; `RESULT.md`: the memory helps AND, not `sr_bin`, and hurts OR | new |
| `results/p3_queue/` | The P3 queue (2,660 jobs, resumable from checkpoints) | new |
| `scripts/p3_final_analysis.py`, `scripts/p3_final_figures.py`, `results/p3_final/` | Descriptive mechanistic follow-up of P3 from the instrumented logs: honest weight concentration, attack-family sensitivity of the interaction, vector contributions and temporal dynamics; `RESULT_FINAL.md` answers the four questions | new |
| `tests/`, `src/**/tests/` | 148 unit and integration tests | new determinism and TRIAGE tests |

Not imported: GRADF's notebooks, the paper drafts, the audit result folders and their analysis scripts, and the local references. Removed after the import: see [Provenance](#provenance).

---

## Quick start

```bash
python -m venv venv && source venv/bin/activate
pip install -r requiriments.txt
python data/download_datasets.py      # MNIST + CIFAR-10 shards under data/processed/
python test_setup.py
CUDA_VISIBLE_DEVICES="" pytest         # 148 tests, on CPU
```

Experiments are run as modules from the repository root, so that `src.*` imports resolve:

```bash
# fixed-rule grid and selector comparison (P1 protocol: canonical root = 100)
python -m src.experiments.exp9_dominance_grid --seeds 42 43 44 45 46 47 48 49 50 51
python -m src.experiments.exp10_selector_comparison --variant b

# AdaAggRL skeleton without RL (CPU)
CUDA_VISIBLE_DEVICES="" python -m scripts.frente1_ablacao_adaaggrl --out results/<experiment> run --mode sr_only --seeds 42

# a grid: one command per line in jobs.txt, 4 at a time, paused on weekdays 7h-18h
bash scripts/launch_grid.sh <experiment> jobs.txt -P 4 --window
```

**Official AdaAggRL (GPU, isolated venv):**

```bash
git clone https://github.com/yjEugenia/AdaAggRL.git external/AdaAggRL && git -C external/AdaAggRL checkout 27b9c18
# build external/.venv_adaaggrl with the versions listed in external/.gitignore
external/.venv_adaaggrl/bin/python scripts/passo2_oficial/run_oficial.py --attack LMP --condition fixed --seed 100 --rounds 500 --q 0.5 --out_dir results/<experiment>/raw

# BloodMNIST: data/raw/medmnist/bloodmnist.npz from MedMNIST v2 (Zenodo record 10519652), then
external/.venv_adaaggrl/bin/python scripts/passo2_oficial/treinar_extrator_bloodmnist.py
external/.venv_adaaggrl/bin/python scripts/passo2_oficial/run_b3.py --dataset BloodMNIST --attack EB --condition fixed --seed 100 --out_dir results/<experiment>/raw
```

The inherited scripts default to fl-gradf's experiment folders under `results/`; pass `--out` (`b26_decomposicao`, `frente1_ablacao_adaaggrl`), `--output_dir` (`pretrain_adaaggrl_extractor`) or `--out_dir` (`passo2_oficial/`) to write to a new experiment folder. `treinar_extrator_bloodmnist.py` writes the extractor to `data/models/`, where the BloodMNIST shim reads it. A 500-round official run takes ~1.5 GPU-hours on an RTX 3050; 4–6 processes saturate the GPU.

---

## Repository layout

```
src/            FL framework, attacks, aggregation rules, detectors, reproduced defenses (baselines)
scripts/        AdaAggRL-skeleton prototypes and the official-code harness (scripts/passo2_oficial/)
data/           dataset download and partitioning scripts (data files are not versioned)
results/        outputs; tables/ and models/ hold the inherited P1 references
tests/          integration tests (unit tests live in src/**/tests/)
config/         FL and network hyperparameters
external/       official AdaAggRL clone and its venv (not versioned)
```

## License

See [`LICENSE`](LICENSE).
