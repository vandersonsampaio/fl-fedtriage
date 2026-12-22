#!/usr/bin/env bash
# E1 option 1 development grid on the PC, 16 processes (author's limit). Jobs with an existing output are
# skipped by triage_grid, so relaunching resumes.
cd /home/notebook/workspace-personal/fl-fedtriage
D=results/e1_features_dev
exec 9>$D/.lock; flock -n 9 || { echo "already running"; exit 1; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=3
echo "$(date '+%F %T') START code $(git rev-parse --short HEAD) dirty=$(git status --porcelain src scripts | wc -l)" >> $D/run.log
nl -nln -w1 -s' ' $D/jobs.txt | xargs -P 16 -L 1 bash -c 'n=$0; a=$(date +%s); "$@" > '$D'/logs/job_$n.log 2>&1; echo "$(date "+%F %T") job $n rc=$? $(( $(date +%s)-a ))s" >> '$D'/run.log'
echo "$(date '+%F %T') E1DEV_END" >> $D/run.log
