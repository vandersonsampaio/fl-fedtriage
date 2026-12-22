# P3: complementary mechanistic analyses

**Date:** 2026-12-06. Descriptive and exploratory throughout. Run on the outputs and instrumented logs already in [`results/p3_confirmation`](../p3_confirmation/RESULT.md) (campaign B, seeds 83–92) and [`results/p3_mechanisms`](../p3_mechanisms/RESULT.md) (campaign A, seeds 62–71); no training was run and no frozen file or analysis was changed. The confirmatory result stands as reported: the memory × rule interaction is confirmed on BloodMNIST (+3.07 p.p., Holm p = 0.002) and not on MNIST (+0.68 p.p., Holm p = 0.161).

**Reproduction:** `venv/bin/python -m scripts.p3_final_analysis` (about 1 min on CPU) writes the four CSVs and `inventory.txt`; `venv/bin/python -m scripts.p3_final_figures` draws the three figures from `temporal_analysis.csv`.

## Data and conventions

- **Inventory** (`inventory.txt`): 2,660 instrumented jobs (7 arms × 19 cells × 10 seeds × 2 datasets), every round present up to the horizon, 10 clients per round (8 honest, 2 Byzantine). The group masses computed from the per-client weights match the per-round log to 1e-15.
- **Horizons:** BloodMNIST H = 250, MNIST H = 150. Every measure is computed on rounds 1..H (`all`) and on rounds H−49..H (`last50`). The summaries in the two RESULT.md files used all 300 BloodMNIST rounds; the values here use the horizon of the primary analysis and so differ slightly.
- **Aggregation:** rounds are averaged within a job, cells within a seed, then the 10 seeds are summarized with a t CI95. Contrasts λ 2 − λ 1 are paired by seed and cell, within a campaign only: OR (`tri_any`) in A; AND (`tri_all`) and cosine (`cos_bin`) in B. Campaigns A and B use different seeds and are compared only descriptively. CIs are marginal, with no multiplicity correction.
- **Weights:** the weight actually applied, after the uniform fallback (weight 1/10 for every client when all raw weights fall below 1e-8). An admitted client gets 1/λ^h, with h the counter after its update. Under λ = 1 every admitted client weighs 1, so the relative honest ESS is 1 by construction outside fallback rounds; the informative quantities are the absolute honest ESS and the level of the relative ESS under λ = 2.
- **Vector contributions:** G_g = Σ_{i∈g} w_i Δ_i / Σ_i w_i. The earlier reports used `byz_share` = ‖G_B‖ / ‖G_B + G_H‖ (column `share_norm`). Here the main measure is the bounded share ‖G_B‖ / (‖G_B‖ + ‖G_H‖) (`share_sum`).
- **Undefined values:** recorded, never replaced by zero. The honest ESS is undefined when the honest mass is zero (at most 5.2% of rounds in any arm, `cos_bin` on MNIST). Cosines with the root are undefined when the group has no weight. The cosine between the groups is not stored; it is reconstructed from ‖G‖² = ‖G_B‖² + ‖G_H‖² + 2 G_B·G_H where both groups have weight. In 22,521 of 214,089 such rounds the smaller norm is below 10⁻⁶ times the larger, the reconstruction is rounding error (all 292 values outside [−1, 1] are among them), and those rounds are left undefined (`negl_cos_BH`). The 191,568 remaining values all lie in [−1, 1], with no clipping.
- **Not usable:** the ratio ‖G_B‖ / ‖G_H‖ is unbounded. Its mean over rounds reaches 10⁶³ when honest weight vanishes, and its per-job median is 0 in most jobs because the Byzantine group is usually weightless, so no aggregate of it is interpretable. It is kept per job in `contribution_analysis.csv` (median over rounds, and its log10) and not used in the text.

## 1. Honest weight concentration

Arm levels (all rounds up to H, mean over cells and seeds):

| dataset | arm | honest ESS (clients) | relative ESS | admitted honest with h > 0 | mean honest h |
|---|---|---|---|---|---|
| BloodMNIST | AND λ 2 / λ 1 | 7.38 / 7.26 | 0.99 / 1 | 0.02 / 0.03 | 0.2 / 0.3 |
| | cosine λ 2 / λ 1 | 3.81 / 4.65 | 0.85 / 1 | 0.31 / 0.33 | 5.6 / 5.9 |
| | OR λ 2 / λ 1 | 2.98 / 4.05 | 0.75 / 1 | 0.45 / 0.52 | 15.9 / 16.6 |
| MNIST | AND λ 2 / λ 1 | 7.20 / 7.25 | 0.99 / 1 | 0.02 / 0.02 | 0.2 / 0.2 |
| | cosine λ 2 / λ 1 | 4.14 / 4.76 | 0.91 / 1 | 0.20 / 0.23 | 5.7 / 6.7 |
| | OR λ 2 / λ 1 | 3.05 / 4.18 | 0.73 / 1 | 0.61 / 0.57 | 10.3 / 12.6 |

Memory effect on the honest ESS (λ 2 − λ 1, clients):

| dataset | AND | cosine | OR |
|---|---|---|---|
| BloodMNIST | +0.13 [+0.12; +0.14], 10/10 > 0 | −0.84 [−0.92; −0.77], 0/10 | −1.08 [−1.11; −1.04], 0/10 |
| MNIST | −0.06 [−0.10; −0.02], 2/10 | −0.63 [−0.77; −0.48], 0/10 | −1.13 [−1.20; −1.05], 0/10 |

- Under OR, about half of the admitted honest clients still carry h > 0 (0.45 and 0.61), so under λ = 2 their weights are 1/2^h and the honest weight falls on fewer clients. The memory removes about one effective honest client out of four, on both datasets and in the last 50 rounds as well (−1.21 and −1.32).
- **The concentration is the same almost everywhere under OR,** whether the memory costs accuracy or not. Across the 19 cells, ΔESS lies between −0.4 and −1.7 clients (the one exception is `fltrust_aligned` on MNIST, +0.47), and its Spearman correlation with Δaccuracy is 0.22 on BloodMNIST (p = 0.37) and 0.18 on MNIST (p = 0.45).
- **Priority cells** (OR, BloodMNIST, `low_mag_backdoor`):
  - **α 0.05:** Δaccuracy −14.3 p.p. [−24.1; −4.5], ΔESS −1.36 [−1.50; −1.22], ΔByzantine mass −0.017 [−0.031; −0.003], so the Byzantine mass falls slightly.
  - **α 0.1:** Δaccuracy −12.1 [−21.5; −2.7], ΔESS −1.35 [−1.50; −1.20], ΔByzantine mass +0.032 [−0.019; +0.083].
  - The loss comes with honest concentration and without more Byzantine mass, but cells with the same concentration and no loss (`gaussian_noise`, `trim_attack`, `krum_collusion`) show that concentration alone does not account for it. Within the two cells, across seeds, the size of the loss is not associated with the size of ΔESS (Spearman −0.12 and −0.19).
- The cosine rule concentrates honest weight as well (−0.84 and −0.63) and still gains from the memory (+2.04 and +1.51 p.p.), so concentration is not harmful by itself. AND barely concentrates: its admitted honest clients almost never carry h > 0.

## 2. Sensitivity of the interaction to attack families

I per seed and cell from the raw outputs of campaign B, equal weight per cell (`interaction_attack_sensitivity.csv`). The full grid reproduces the confirmatory means.

| family left out | BloodMNIST I (p.p.) | seeds > 0 | Δ vs full | MNIST I (p.p.) | seeds > 0 | Δ vs full |
|---|---|---|---|---|---|---|
| none (19 cells) | +3.07 [+1.77; +4.37] | 10/10 | | +0.68 [−0.42; +1.79] | 7/10 | |
| `gaussian_noise` | **+1.02** [−0.56; +2.61] | 6/10 | −2.05 [−2.63; −1.47] | **+1.36** [+0.32; +2.39] | 8/10 | +0.67 [+0.31; +1.04] |
| `sign_flipping` | +3.44 [+1.90; +4.98] | 10/10 | +0.36 | +0.24 [−1.08; +1.57] | 6/10 | −0.44 |
| `label_flipping` | +4.08 [+2.89; +5.27] | 10/10 | +1.01 | +1.00 [−0.29; +2.29] | 7/10 | +0.32 |
| `trim_attack` | +2.88 [+1.82; +3.94] | 10/10 | −0.20 | +0.49 [−0.55; +1.53] | 6/10 | −0.19 |
| `krum_collusion` | +3.69 [+2.07; +5.32] | 10/10 | +0.62 | +0.72 [−0.48; +1.91] | 7/10 | +0.03 |
| `low_mag_backdoor` | +3.33 [+1.76; +4.90] | 10/10 | +0.26 | +0.64 [−0.51; +1.79] | 7/10 | −0.04 |
| `fltrust_aligned` (1 cell) | +3.07 [+1.69; +4.44] | 10/10 | −0.01 | +0.38 [−0.77; +1.53] | 7/10 | −0.30 |

Additive contributions (sum of a family's I over its cells / 19; they add up to the full grid exactly):

| family (cells) | BloodMNIST (p.p.) | share of +3.07 | MNIST (p.p.) |
|---|---|---|---|
| `gaussian_noise` (3) | **+2.21** [+1.75; +2.67] | 72% | **−0.46** [−0.86; −0.06] |
| `trim_attack` (3) | +0.65 [−0.27; +1.57] | 21% | +0.27 [−0.37; +0.91] |
| `low_mag_backdoor` (3) | +0.27 [−0.15; +0.68] | 9% | +0.14 [−0.21; +0.50] |
| `sign_flipping` (3) | +0.18 [−0.23; +0.59] | 6% | +0.48 [+0.20; +0.77] |
| `fltrust_aligned` (1) | +0.17 [+0.02; +0.32] | 5% | +0.32 [+0.18; +0.47] |
| `krum_collusion` (3) | −0.04 [−0.46; +0.39] | −1% | +0.08 [−0.14; +0.31] |
| `label_flipping` (3) | −0.36 [−1.10; +0.38] | −12% | −0.16 [−0.49; +0.18] |

The MNIST mean is +0.68 with mixed signs, so percentage shares there are not interpretable and are not given.

## 3. Admission, weight and vector contribution

Memory effect (λ 2 − λ 1) over the 19 cells, all rounds up to H:

| dataset | rule | Δaccuracy at H (p.p.) | ΔByzantine mass | ΔByzantine share ‖G_B‖/(‖G_B‖+‖G_H‖) | Δ‖G_B‖ | Δfallback |
|---|---|---|---|---|---|---|
| BloodMNIST | AND | +5.11 [+4.28; +5.95] | −0.037 [−0.039; −0.036] | **−0.146** [−0.154; −0.139] | −2.72 | 0 |
| | cosine | +2.04 [+0.91; +3.18] | −0.002 [−0.004; +0.001] | −0.035 [−0.041; −0.030] | −0.69 | +0.002 |
| | OR | −3.66 [−5.32; −2.00] | **+0.020** [+0.016; +0.025] | +0.016 [+0.010; +0.021] | −0.005 | +0.003 |
| MNIST | AND | +2.20 [+1.56; +2.83] | −0.023 [−0.026; −0.020] | −0.058 [−0.075; −0.041] | −0.62 | 0 |
| | cosine | +1.51 [+0.66; +2.37] | −0.024 [−0.029; −0.018] | −0.062 [−0.071; −0.052] | −0.71 | 0 |
| | OR | −0.64 [−1.39; +0.11] | −0.016 [−0.020; −0.011] | −0.027 [−0.034; −0.020] | −0.03 | +0.006 |

- **Mass and vector contribution move together, but not in proportion.** Where the memory helps (AND, cosine), the Byzantine share of the update falls more than the Byzantine mass, because the memory takes weight first from the large-norm Byzantine updates. Under the cosine rule on BloodMNIST the mass does not change (−0.002) while the share falls (−0.035) and ‖G_B‖ falls by 0.69.
- Across the 19 cells, the memory gain in accuracy tracks the fall in Byzantine share for AND (Spearman −0.94 on BloodMNIST, −0.69 on MNIST) and for the cosine rule (−0.69, −0.83), but not for OR (+0.31, +0.11).
- **Gaussian noise (B):** without memory, `tri_all` lets the noisy updates dominate the aggregate. On BloodMNIST its Byzantine share is 0.53–0.75, with ‖G_B‖ = 14.6–20.3 against ‖G_H‖ = 0.35–0.46; the memory brings the share to 0.02–0.20 (Δ −0.51 to −0.55) and accuracy rises by 14–32 p.p. `cos_bin` already admits less noise (share 0.10–0.14), so the memory has less to remove (Δ −0.10 to −0.13, accuracy +7 to +12 p.p.). On MNIST the order reverses at α 0.05 and 0.1. There the memory removes little of `tri_all`'s noisy share (0.37 → 0.34 and 0.09 → 0.03, Δ −0.03 and −0.06) and most of `cos_bin`'s (0.25 → 0.004 and 0.17 → 0.01, Δ −0.25 and −0.16), so it helps `cos_bin` more (+13.3 and +9.8 against +7.7 and +4.3 p.p.). That is where the confirmatory interaction changes sign between the datasets.
- **FLTrust-aligned, α 0.5:** the memory amplifies the adversarial mass, and only secondarily the fallback. On BloodMNIST it raises the Byzantine share of `cos_bin` from 0.29 to 0.90 and of OR from 0.35 to 0.89, with fallback rising from 0 to 0.028 and from 0.026 to 0.082; under AND the share moves from 0.28 to 0.32 with no fallback. On MNIST `cos_bin` is Byzantine-dominated with or without memory (share 0.92 and 0.98), and the memory raises OR's share from 0.50 to 0.61 and its fallback from 0.31 to 0.38.
- **Low-magnitude backdoor, OR, BloodMNIST:** no contribution measure changes with the memory. Byzantine share Δ −0.011 at α 0.05 and +0.027 at α 0.1; Byzantine mass, norms and cosines with the root are all within a few hundredths. The −14 and −12 p.p. are not accompanied by any Byzantine measure in the logs.
- **Group cosines** (descriptive): for AND and for `sr_bin_lam1` the Byzantine and honest contributions point in opposite directions where both are weighted (mean cos(G_B, G_H) −0.37 to −0.43); for the cosine rule and for OR they are close to orthogonal (−0.17 to +0.07).

## 4. Temporal dynamics

Figures: [`fig_gaussian_noise.png`](fig_gaussian_noise.png), [`fig_low_mag_backdoor.png`](fig_low_mag_backdoor.png), [`fig_fltrust_aligned.png`](fig_fltrust_aligned.png) (per-round means over seeds with pointwise CI95, 9-round moving average). Windows below: rounds 1–50, 51 to H−50, and the last 50, λ 2 − λ 1 on the window-mean accuracy (fraction).

- **Gaussian noise:** the memory gains build up over the first 50–80 rounds and then persist to H. AND on BloodMNIST: +0.13 → +0.27 → +0.29 at α 0.05; +0.15 → +0.27 → +0.23 at α 0.5, peaking near round 56 and easing slightly. The fall in Byzantine share deepens over time (AND, BloodMNIST α 0.05: −0.07 → −0.59 → −0.77). The MNIST reversal at α 0.05 and 0.1 is present from about round 10 and stays.
- **Low-magnitude backdoor, OR:** the gap opens in the first 20–30 rounds and does not close (α 0.05: −0.048 → −0.075 → −0.094; α 0.1: −0.074 → −0.079 → −0.065). The honest ESS gap is present from round 10 to H (about 2 against 3.5 effective clients). Under both λ the mean honest counter grows almost linearly to about 50–65 by round 250: some honest clients are excluded almost every round.
- **FLTrust-aligned:** the rise in Byzantine share appears in the first 25–50 rounds and persists (`cos_bin`, BloodMNIST: +0.41 → +0.65 → +0.69). The accuracy cost of the cosine rule persists on BloodMNIST (−0.064 → −0.050 → −0.045) and grows on MNIST (−0.031 → −0.050 → −0.058). For OR on BloodMNIST the cost is transient (−0.062 → −0.011 → +0.005) even though its higher Byzantine share persists.

## Answers to the four questions

1. **Is there evidence of honest weight concentration under OR?** *Favorable* for the concentration itself: the memory lowers the honest ESS by about 1.1 effective clients out of 4 on both datasets (CI excludes zero, 0/10 seeds positive), because half of the admitted honest clients carry h > 0. *Insufficient* for concentration as the explanation of OR's loss: it is just as large in cells with no loss, it is not associated with the loss across cells or across seeds, and the cosine rule concentrates comparably and gains. In the priority cells (`low_mag_backdoor` α 0.05 and 0.1) the loss comes with concentration and without more Byzantine mass, but no logged measure singles those cells out. Limitation: the logs do not record which honest clients carry the weight or how useful their updates are.
2. **How much does the interaction depend on Gaussian noise?** *Strongly on BloodMNIST:* its 3 cells contribute +2.21 of the +3.07 p.p. (72%). Without them the interaction is +1.02 p.p. [−0.56; +2.61] with 6/10 seeds positive, so the rest of the grid alone does not establish it. *On MNIST the opposite:* Gaussian noise pulls the interaction down (−0.46); without it, +1.36 [+0.32; +2.39], 8/10. No other family changes the BloodMNIST result by more than about 1 p.p. This is a descriptive decomposition of a confirmed result: it does not change the confirmation and is not a new test.
3. **Does the fall in Byzantine mass come with a fall in vector contribution?** *Favorable* where the memory helps: under AND and under the cosine rule the Byzantine share of the update falls with the mass and by more than the mass (cosine on BloodMNIST: share −0.035 with mass unchanged), and the size of that fall tracks the accuracy gain across cells (Spearman −0.69 to −0.94). Under OR neither the mass nor the share falls on BloodMNIST. Limitation: norm and alignment are not direct measures of harm, and the association across cells is not mediation.
4. **Are the patterns persistent or transitory?** *Persistent* in most cases: they build up over the first 25–80 rounds and hold to the horizon (gains under Gaussian noise; OR's loss and honest concentration under the low-magnitude backdoor; the higher Byzantine share under FLTrust-aligned for the cosine rule and OR). The exception is OR under FLTrust-aligned on BloodMNIST, whose accuracy cost disappears after about round 100 while its Byzantine share stays high.

## Limitations

- Every analysis here is exploratory, with marginal CIs and no correction; campaign A uses seeds 62–71 for the fifth time.
- Mechanistic measures exist only for the seven instrumented arms. The OR contrast (A) and the AND and cosine contrasts (B) use different seeds and are not paired with each other.
- With 8 honest and 2 Byzantine clients per round, the quartiles of the counters are coarse, and only the mean and maximum are meaningful for the Byzantine group.
- The update vectors are not stored. The cosine between the groups is reconstructed and undefined where one group's contribution is negligible, and no per-client measure of update quality is available.
- Associations between trajectories, or across cells, are not causal.

## Implications for the article

- The confirmed BloodMNIST interaction is mostly a Gaussian-noise effect: the memory removes high-norm noisy updates that the AND rule admits. The article should say so and report the leave-one-family-out value (+1.02 p.p., CI including zero) next to the confirmatory +3.07.
- The mechanism of the memory can be stated with measurements rather than as a hypothesis: under AND it lowers the Byzantine share of the aggregate update (−0.146 on BloodMNIST), more than the Byzantine weight mass. The MNIST non-replication is consistent with the memory removing more of the cosine rule's noisy contribution than of the AND rule's there.
- OR's loss with memory should be reported as not explained by the available logs. Honest concentration is present but not discriminating, and it should not be offered as the cause.
- The FLTrust-aligned cell shows a failure mode of the memory under the cosine rule and OR (it amplifies an aligned adversary), from which the AND rule is protected; it fits the design argument for the AND.
