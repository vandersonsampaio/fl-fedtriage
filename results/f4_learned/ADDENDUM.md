# Addendum 1 to the F4 preregistration — bug in the pretraining of `gradf` and `fedstrategist` on BloodMNIST

**Date:** 2026-11-21, written about one hour after the freeze (commit `9fc41ea`) and the launch of the grid, before any accuracy of the grid was read (the only output read was the dispatcher's DONE/FAIL log).

## What happened

Job 7 of `jobs.txt` (`gradf`, BloodMNIST, `label_flipping`, α 0.5, seed 62) failed after 8 s with `IndexError: index 8 is out of bounds for axis 1 with size 8`. The learners that `src/utils/data_loader.py` builds for pretraining (`generate_detection_dataset`, `generate_selector_experiences`, `generate_rotating_selector_experiences`) received `n_classes` but not `n_classes_data`, which stayed at its default of 10. Under `label_flipping` the Byzantine labels were then flipped as y → 9 − y, so on BloodMNIST (8 classes) labels 0 and 1 became 9 and 8, which do not exist.

## Scope

- Only the pretraining of `gradf` and `fedstrategist` (which share it), only on BloodMNIST, only under `label_flipping`: 3 cells × 10 seeds × 2 systems = 60 jobs (`rerun_jobs.txt`). In those jobs the run either fails (when a Byzantine client holds class 0 or 1) or completes with a pretraining that saw a different flip than the grid uses.
- MNIST has 10 classes, so the default was right there; checked: `gradf` and `fedstrategist` on MNIST give the same trajectory before and after the fix, |Δ| = 0. No other attack of the grid uses `n_classes_data`. `tri_all`, `fltrust`, `adaaggrl`, `tars`, `adabfl` and `random` do not use this code.
- The A9 check did not catch it because it used α 0.05, where the Byzantine clients of seed 82 hold neither class.

## Why it is fixed and not reported as a failure

§8 says that a system failing for a reason found after the freeze is reported as failed, not removed. That clause is meant for a defense that cannot run on a dataset; this is an integration bug of ours that handicaps two competing defenses. Leaving it would bias L1 and L3–L7 in favor of `tri_all`. Fixing it removes that handicap, so the comparison becomes more conservative for `tri_all`. No system configuration, hypothesis, test or analysis changes.

## Fix and execution

- `src/utils/data_loader.py`: the pretraining learners receive `n_classes_data=n_classes or 10`. With 10 classes this is the previous behavior.
- Verified on the PC: the failing job now runs for both systems; MNIST unchanged; the unit tests of `src/defense`, `src/triage` and `src/classification` pass (84).
- On vm3, the grid and the cost measurement run to the end with the frozen code (the cost cells, `sign_flipping` and `gaussian_noise`, do not use the changed code). Then the fix is installed, checked against `ADDENDUM.sha256`, the 60 outputs of `rerun_jobs.txt` are moved to `superseded/` (kept, not analysed), and the 60 jobs are run again with the fixed code. The analysis reads only the rerun outputs for these 60 jobs.
