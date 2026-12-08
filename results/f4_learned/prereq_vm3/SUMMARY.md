# F4 prerequisites on vm3 (2026-11-21, code of commit ccf7374)

Launcher: `run_f4pre.sh`. Environment as in every VM grid (1 thread per process, `OPENBLAS_CORETYPE=Haswell`, `ONEDNN_MAX_CPU_ISA=AVX2`, `PYTHONHASHSEED=0`), 4 processes.

**A9 — determinism (§7.3).** 8 systems (`random`, `gradf`, `fedstrategist`, `adaaggrl`, `tars`, `adabfl`, `tri_all`, `fltrust`), both datasets, `label_flipping` α 0.05, seed 82, 6 rounds, `--server_steps median`, run twice in fresh processes (`a9/r1`, `a9/r2`): **|Δ| = 0 in all 16 pairs.**

**Step parity reaches the systems that use the root update.** The same runs in native mode (`a9/native`) differ from the parity runs for `gradf`, `fedstrategist`, `tars`, `tri_all` and `fltrust` (max |Δ accuracy| 0.008–0.34 over 6 rounds) and are identical for `adaaggrl` and `adabfl`, which never train on the root.

**A11 — timing pilot (§7.5).** `sign_flipping` α 0.1, seed 82, 10 rounds, parity, 4 jobs at a time (`a11/`). Seconds per round (server part in parentheses) and one-off pretraining:

| System | BloodMNIST | MNIST | Pretraining (Blood / MNIST) |
|---|---|---|---|
| `adaaggrl` | 3.15 (2.87) | 4.79 (3.82) | — |
| `tri_all` | 2.24 (2.00) | 4.04 (3.17) | — |
| `gradf` | 0.64 (0.33) | 1.20 (0.39) | 111 s / 192 s |
| `random` | 0.43 (0.10) | 1.20 (0.19) | — |
| `fedstrategist` | 0.37 (0.08) | 0.94 (0.15) | 112 s / 195 s |
| `tars` | 0.36 (0.05) | 0.99 (0.12) | — |
| `adabfl` | 0.32 (0.01) | 0.93 (0.01) | — |
| `fltrust` | 0.28 (0.04) | 0.99 (0.12) | — |

**Estimate of §9.** Scaling these rates to full horizons, with BloodMNIST's per-round rate corrected by the ratio between `tri_all`'s rate in the root-20 grid (3.7 s/round over 300 rounds) and in this pilot (2.24): about 4,100 s per (cell, seed) for the 8 systems on BloodMNIST and 2,650 s on MNIST, so 190 × 6,750 s / 4 processes ≈ 89 h (≈ 3.7 days) for the 3,040 jobs on vm3. No accuracy from the pilot is used.
