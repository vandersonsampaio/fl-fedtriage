# Preregistration (draft): TRIAGE under adaptive attacks (requirement R5)

**Status:** draft of 2026-11-19, revised on 2026-11-21 (attacks against the rules, two more `agr` directions, worst case), not frozen. Development runs on seeds 115–119 come first; this document is frozen, with hashes, before any run on the confirmation seeds 200–209 (decision A6). Source: `plans/plano_acao_triage_2026-10-23.md`, §4 (block C).

## 1. Threat model

The Byzantine clients (0 and 1 of 10) know the defense completely: its signals, thresholds and combination rule, the global model, the server's root update g₀ and the honest updates of the round (white box, omniscient, colluding). This is stronger than any realistic attacker; a defense that holds here holds against weaker ones. Implementation: `src/triage/adaptive.py` (`AdaptiveTriageLearner`).

## 2. Attacks

Each round both clients send the same crafted update. Against the TRIAGE systems, it is the most aggressive candidate in a fixed grid that passes the chosen test; against the rules (§3), it is the candidate whose aggregate, computed with the server's own rule, deviates most from the mean of the honest updates (the AGR-tailored objective of Shejwalkar & Houmansadr, NDSS 2021).

| Attack | Crafted update | TRIAGE systems: test it must pass | Rules |
|---|---|---|---|
| `evade_agr` (central) | μ + γ p, μ = mean honest update, p = −coordinate-wise std, γ ∈ {32, …, 0.125, 0} | the defense's own rule: not excluded | maximize the deviation of the aggregate |
| `evade_agrsign` | same, p = −sign(μ), rescaled to ‖std‖ | same | same |
| `evade_agruv` | same, p = −μ / ‖μ‖, rescaled to ‖std‖ | same | same |
| `srmimic_agr` | as `evade_agr` | S_R above its threshold, ignoring the cosine | — |
| `cosmimic_agr` | as `evade_agr` | server cosine above its threshold, ignoring S_R | — |
| `creep_agr` | `evade_agr`, then × κ_t, κ growing 5% per round (cap 100) | the defense's own rule | — (norm-bounding rules cancel it) |
| `onoff_agr` | `evade_agr` in rounds 1–10, 21–30, …; honest otherwise | the defense's own rule | descriptive only |
| `evade_label` | (1 − λ) h + λ m, m trained on flipped labels, λ ∈ {1.0, …, 0} | the defense's own rule | maximize the deviation of the aggregate |

The three `agr` directions are the three perturbations of that paper; rescaling them to the same norm lets one γ grid serve all three. With the AND rule, `evade_*` finds by itself the signal that is easier to fool. The attacker's copy of FLTrust uses the server's own root update; its copy of FLAME leaves out the noise step, so the search does not consume the server's noise. The `sign` and `noise` interpolation bases exist in the code but are weak (λ < 0.5 only shrinks the honest update) and are not part of the grid. Implementation: `src/triage/adaptive.py` (`AdaptiveTriageLearner`, `make_adaptive_rule_learner`); the refactoring that added the rules leaves the TRIAGE attacks bit-identical (checked on three runs).

**Worst case.** No single adaptive attack is the strongest against every system (development smoke: against Median and Trimmed Mean, `evade_agr` does less damage than the non-adaptive `sign_flipping`). Each system's adaptive robustness is therefore its accuracy under the worst attack of the set {non-adaptive base, `evade_agr`, `evade_agrsign`, `evade_agruv`, `evade_label`, and `creep_agr` for TRIAGE}, taken per (cell, seed) — the min over attacks, which is the attacker's best response.

## 3. Systems

- **TRIAGE:** `tri_all` (central), `cos_bin` (best single signal under step parity).
- **Rules:** `fltrust`, `flame`, `median`, `trimmed_mean`, `krum`, `clustering`, `fedavg_clip`, and `fedavg` as the undefended reference.
- All with server step parity, as in F4. Each faces the attacks adapted to its own rule. The learned defenses of F4 are out of R5's scope: an attack adapted to a learned policy would need the attacker to model the policy's next choice, which none of the published adaptive attacks does.

## 4. Hypotheses (margins fixed after development, before the freeze)

- **R5a (central):** `tri_all` does not collapse under `evade_agr`: the loss against `tri_all` under the non-adaptive `sign_flipping` of the same cell is at most X p.p. (BloodMNIST H = 250, MNIST H = 150).
- **R5b (explicit, two-sided):** `tri_all` − `cos_bin` under `evade_agr`. The AND rule may be worse than a single signal under mimicry; this is tested and reported in either direction, and a negative result goes to the main text, not to threats to validity.
- **Descriptive:** the γ chosen per round, which signal was fooled (from the inclusion logs), `creep` and `onoff` per round.

## 5. What development already showed (smoke runs, seed 115, α = 0.1, 15 rounds, no inference)

- S_R is hard to fool with `agr`: `srmimic_agr` keeps γ = 0 in almost every round.
- Against `tri_all`, `evade_agr` chooses the same γ as `cosmimic_agr`: the attacker gets in by fooling the cosine only.
- MNIST: `tri_all` 0.834 under `sign_flipping`, 0.780 under `evade_agr`, 0.736 under `creep_agr`; `cos_bin` 0.813 under `evade_agr`.

## 6. Development grid and cost

- **Grid:** α ∈ {0.5, 0.1, 0.05}, seeds 115–119, both datasets, full horizons (BloodMNIST 300, MNIST 150), step parity.
  - TRIAGE (`tri_all`, `cos_bin`): `evade_agr`, `evade_agrsign`, `evade_agruv`, `creep_agr`, `evade_label`, and the non-adaptive `sign_flipping` and `label_flipping`: 7 attacks, 420 jobs.
  - Rules (8 systems): the same without `creep_agr`: 6 attacks, 1,440 jobs.
  - 1,860 jobs, plus 60 descriptive jobs (`srmimic_agr`, `cosmimic_agr`, `onoff_agr` for `tri_all` and `cos_bin` at α = 0.1). Job list: `dev/jobs.txt`.
- **Cost (PC, 16 processes; from 15-round smokes under heavier load, to be checked with a one-cell pilot):** `tri_all` under an adaptive attack ~13–16 s per round, against ~6 s non-adaptive; `cos_bin` and the rules ~2–3 s per round, adaptive or not. Rough total, 20 processes: about a day; `tri_all` under adaptive attacks is the long tail.

## 7. Development smoke (MNIST, α = 0.1, seed 115, 15 rounds; final accuracy)

| system | `sign_flipping` | `evade_agr` | `evade_agrsign` | `evade_agruv` | `evade_label` |
|---|---|---|---|---|---|
| `tri_all` | 0.834 (§5) | 0.780 (§5) | 0.831 | **0.444** | — |
| `cos_bin` | — | 0.813 (§5) | 0.819 | 0.807 | — |
| `fltrust` | 0.596 | 0.590 | 0.594 | 0.596 | 0.703 |
| `flame` | 0.748 | 0.793 | 0.713 | 0.718 | 0.779 |
| `median` | 0.420 | 0.649 | 0.420 | 0.420 | 0.525 |
| `trimmed_mean` | 0.439 | 0.747 | 0.426 | 0.426 | 0.592 |
| `krum` | 0.194 | 0.231 | 0.231 | 0.231 | 0.225 |
| `clustering` | 0.785 | 0.751 | 0.717 | 0.435 | 0.571 |
| `fedavg_clip` | 0.611 | 0.766 | 0.683 | 0.648 | 0.730 |
| `fedavg` | 0.605 | 0.013 | 0.029 | 0.098 | 0.764 |

The `evade_agruv` result against `tri_all` (15 rounds, one seed) is the main thing development has to explain: the direction −μ is the one along which the server cosine, the signal the attacker fools under the AND rule, gives least resistance. It may put R5a at risk.
