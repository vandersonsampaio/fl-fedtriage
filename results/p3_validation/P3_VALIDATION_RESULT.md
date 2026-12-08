# P3: validation of the paper's results and figures

**Date:** 2026-12-07. Built only from results already on disk; no training was run and no frozen file or earlier
analysis was changed. Repository at `3a08cabb`; the two scripts below are new and not yet committed.

## Reproduction

```
venv/bin/python -m scripts.p3_validation            # ~10 s on CPU: every CSV below and checks.txt
venv/bin/python -m scripts.p3_validation_figures    # figures/Fig-{Comparative,Attacks,Mechanisms}.tex
```

The figure sources are written from the CSVs; no plotted number is typed by hand.

## Sources

| Block | Path | Seeds | Horizon | Runs read |
|---|---|---|---|---|
| F3, native server steps (13 systems + 4 at root 20 + no-attack FedAvg) | `results/f3_confirmation/raw` | 62–71 | 250 / 150 | 6,140 |
| F4, server step parity (`@stmedian`, 8 systems) | `results/f4_learned/raw` | 62–71 | 250 / 150 | 3,040 |
| Trigger backdoor (ASR) | `results/backdoor/raw`, `results/flame/raw` | 72–76 | 150 | 480 |
| Mechanisms (job-level rows of the instrumented logs) | `results/p3_final/{honest_weight_concentration,contribution_analysis}.csv` | A 62–71, B 83–92 | 250 / 150 | 2,660 jobs |

Accuracy is the value at round H (proportion 0–1, the unweighted mean of the ten clients' local test
accuracies); ASR is a proportion 0–1. Missing values are NA. Seed is the unit: the mean of a seed's cells, then
a t CI95 over seeds.

## Coverage

- Every expected run is present and complete: 190/190 per system and dataset in both protocols, 30/30 for the
  no-attack ceiling; `status != ok` in 0 of 9,180 files (`coverage.csv`).
- The two protocols ran **different sets of defenses**. Only `tri_all` and `fltrust` are in both. F3 only:
  `cos_bin`, `sr_bin`, `cosserver_only`, `flame`, `fedavg`, `trimmed_mean`, `median`, `clustering`, `krum`,
  `oracle_uniform` and the root-20 variants. F4 only: `gradf`, `random`, `fedstrategist`, `adaaggrl`, `tars`, `adabfl`.
- F3 and F4 log no ASR, and the grid's `low_mag_backdoor` has no trigger, so an ASR for the 19-cell grid does not
  exist. `backdoor_summary.csv` comes from the separate trigger experiment (development seeds, H = 150).
- TRIAGE identity: `tri_all` = AND, λ = 2, b = 0.5, root 100, seeds 62–71, H = 250 (BloodMNIST) and 150 (MNIST).
- 19 cells: 6 families × α ∈ {0.05, 0.1, 0.5} plus `fltrust_aligned` at α = 0.5 only.
- Run counts in the paper: F3 6,140 = 16 × 190 + 30 per dataset × 2 ✓. F4 3,256 = 3,040 grid + 156 cost + 60
  reruns of the `gradf`/`fedstrategist` label-flipping jobs after the pretraining fix (`f4_learned/ADDENDUM.md`).
  The 60 reruns replace outputs, so the distinct runs are 3,196.

## Published contrasts: all reproduced

TRIAGE − reference, p.p., paired by cell and seed (`comparative_contrasts.csv`):

| Claim in the paper | Recomputed |
|---|---|
| BloodMNIST F3: best signal (cos_bin) 3.36, FLTrust 2.74, FLAME 6.89, Holm p 0.003 | 3.362, 2.744, 6.889; Holm p 0.0029 (`f3_confirmation/confirm_tests.csv`) |
| Oracle −1.18 / −1.30 | −1.183 / −1.298 |
| MNIST F3 best signal 0.92 | 0.917 |
| F4: FedStrategist 5.66 [4.50; 6.81]; MNIST AdaAggRL 3.23 | 5.657 [4.504; 6.811]; 3.229 |
| F4 L3–L8: 6.21, 5.66, 6.95, 7.19, 15.33, 9.96 | identical |
| Random − GRADF 3.17 / 3.90 | 3.17 / 3.90 |
| Per cell, BloodMNIST: 10/6/3 vs cos_bin (F3), 9/8/2 vs FedStrategist (F4) | identical; same lost cells |
| Factorial M and I (Tab. I) with CIs | identical |
| Campaign B: I +3.07 [1.77; 4.37] Holm 0.002; +0.68 [−0.42; 1.79] Holm 0.161 | identical (`p3_confirmation/RESULT.md`) |
| Gaussian noise 72% of I; without it +1.02 [−0.56; 2.61]; MNIST +1.36 [0.32; 2.39] | 0.719; identical |

The absolute F4 means previously reconstructed from rounded contrasts were within 0.05 p.p. of the recomputed
ones on BloodMNIST; the MNIST F4 means, which were missing, are now available.

## Divergences found

1. **Paper, Results V.A:** the fourth per-cell loss of TRIAGE against the best signal on MNIST is
   `sign_flipping` α 0.5 (−0.70 p.p., SE 0.28), not Gaussian noise. Corrected in the working copy.
2. **Not reported in the paper:** on BloodMNIST (F3) plain FedAvg beats TRIAGE in 8 of 19 cells (label flipping
   α 0.05 and 0.5, sign flipping α 0.05 and 0.5, low-magnitude backdoor α 0.1 and 0.5, FLTrust-aligned, Krum
   collusion α 0.5). By family: FLTrust-aligned −5.6 p.p. and low-magnitude backdoor −1.8 p.p. Added to the
   working copy.
3. **ASR provenance:** the paper did not say that the 52–100% / 97–100% ASR comes from a separate experiment
   (trigger backdoor, seeds 72–76, H = 150). Stated in the working copy, with FedAvg's range (62–100% / 96–100%).
4. **Fallback wording:** the code (`src/triage/rule.py:167`) switches to uniform weights when the **sum** of raw
   weights is below 1e-8. The paper says exactly this (Σ w < ε). `results/p3_final/RESULT_FINAL.md` says "when
   all raw weights fall below 1e-8", which is weaker: sum < 1e-8 implies each weight < 1e-8, not the reverse.
   The report's wording is imprecise; the paper is right.
5. **Absolute mechanism levels qualify one reading:** with memory, the Byzantine mass under AND is comparable
   to the other rules (BloodMNIST 0.086 vs 0.089 cosine and 0.098 OR), but its Byzantine share S_B stays the
   highest (0.19 vs 0.095 and 0.100; MNIST 0.22 vs 0.12 and 0.07). The paper reported only the λ 2 − λ 1 changes.
   A qualifying sentence was added to Results V.C and to the Discussion.

## Mechanisms

`mechanisms_absolute.csv` and `mechanisms_contrasts.csv`, windows `all` (rounds 1..H) and `last50`. The arm
levels match the `arm_overall` rows of `scripts.p3_final_analysis` to 8.9e-16 (224 levels). The levels and the
λ 2 − λ 1 contrasts in the paper are reproduced: P_B −3.7 / −0.2 / +2.0 and S_B −14.6 / −3.5 / +1.6 p.p. on
BloodMNIST (AND / cosine / OR); P_B −2.3 / −2.4 / −1.6 and S_B −5.8 / −6.2 / −2.7 on MNIST; ESS_H 7.38 / 3.81 / 2.98
and 7.20 / 4.14 / 3.05 with memory.

- **Undefined values:**
  - ESS_H is undefined in at most 5.2% of rounds (cosine on MNIST), 0 under AND.
  - S_B is never undefined: in no round are both group norms zero.
  - Both are exported per arm in `undefined_fraction`.
- **S_R** was instrumented only at λ = 1 (campaign A), so it has levels and no contrast.
- **The oracle and FedAvg reference values in the figure are theoretical**, not measured.

## Figures and paper

Working copy: `plans/P3_validado/` (`plans/P3/` untouched).

- **`Fig-Comparative.tex`:** two panels (datasets). In each, the F3 defenses are one group and the F4 defenses
  another. Bars show absolute accuracy with CI95. The oracle appears only in F3. The no-attack FedAvg value is
  given in the caption.
- **`Fig-Attacks.tex`:** replaces the win/tie/loss chart. It is a 2 × 2 figure (dataset × protocol) of accuracy
  per attack family, with the alphas averaged within seed. References are fixed in advance:
  - F3: cos_bin, FLTrust, FLAME;
  - F4: the best learned defense by overall mean (FedStrategist on BloodMNIST, AdaAggRL on MNIST) and FLTrust.
- **`Fig-Mechanisms.tex`:** six panels (2 datasets × ESS_H, P_B, S_B) with absolute bars for λ 1 and λ 2. Each
  metric uses a common scale across datasets. Reference lines: the oracle at ESS_H = 8, and P_B = 0.2 for
  FedAvg (theoretical).
- **`main.tex` changes:**
  - the algorithm2e package and its settings were removed (unused);
  - the Design section states which defenses each protocol ran;
  - the Metrics section states where ASR comes from;
  - divergences 1–3 and 5 above are applied in the text.
- **Build:** the full IEEEtran article compiles (latexmk, pdflatex) with 0 errors, 0 undefined references or
  citations and 0 overfull boxes, to **8 pages**: body through page 8, references [16]–[22] on page 8. This
  machine's TinyTeX lacks `IEEEtran.cls`, so the build used the local IEEEtran v1.8b. Every float was inspected
  rendered.

## Open items

- The bibliography has three placeholders: [10] P1, [14] SLR2 and [15] P2. The authors' e-mails are still marked
  `\afazer`.
- `Fig-Attacks` cites supplementary material for the per-cell comparison of every defense. The data are in
  `attack_summary.csv` and `comparative_cells.csv`, but the supplement document does not exist yet.
- `fig1.tex` and `fig2.tex` in `plans/P3` are not included by `main.tex`. The second plots development seeds.
- The six-page limit no longer applies: the author is moving to a venue that allows 8 pages. The new venue's
  rules still have to be checked.
