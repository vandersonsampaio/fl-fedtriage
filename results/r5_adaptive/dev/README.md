# R5 development runs (seeds 115–119)

Exploratory development grid of `results/r5_adaptive/PREREGISTRATION.md` §6 (draft), run on the PC with 20 processes (1 thread each), code from commit `c0f1d2b` on. Nothing here is a confirmation; it sets the margins and the grid of the R5 preregistration before the confirmation on seeds 200–209.

- `jobs.txt`: 1,860 grid jobs, 60 descriptive jobs (`srmimic_agr`, `cosmimic_agr`, `onoff_agr` at α = 0.1), and 210 `tri_all_sc` jobs (the norm cap of D2, added on 2026-11-21 after the first runs showed `tri_all` collapsing under large-norm adaptive updates).
- `run.log`: one line per finished job, plus START / STOPPED / R5DEV_END.
- **Interruptions.** `stop.sh` drains: the running jobs finish and no new one starts. `start.sh` runs every job without an output CSV. `scripts/triage_grid.py` checkpoints each job (`ckpt/`, at most every 2 minutes) and resumes from it, with the same trajectory as an uninterrupted run (checked on five systems/attacks, including the adaptive state and FLAME's noise); a job interrupted without a checkpoint starts again from round 1. Resumed outputs carry a `resumed_from` column, and their `sec` counts only the time after the resume.
