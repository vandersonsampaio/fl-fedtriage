#!/usr/bin/env bash
# Starts (or resumes) the R5 development grid on the PC with $1 processes (default 10): removes STOP, runs every job of
# jobs.txt without an output CSV; interrupted jobs resume from their checkpoint (dev/ckpt/). Detached.
cd /home/notebook/workspace-personal/fl-fedtriage
D=results/r5_adaptive/dev
exec 9>$D/.lock; flock -n 9 || { echo "already running"; exit 1; }
rm -f $D/STOP
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p $D/logs
echo "$(date '+%F %T') START code $(git rev-parse --short HEAD) dirty=$(git status --porcelain src scripts | wc -l) pending=$(../fl-fedmed/venv/bin/python $D/pending.py | wc -l)" >> $D/run.log
../fl-fedmed/venv/bin/python $D/pending.py | xargs -P "${1:-10}" -L 1 bash $D/job.sh
if [ -f $D/STOP ]; then echo "$(date '+%F %T') STOPPED (drained)" >> $D/run.log
else echo "$(date '+%F %T') R5DEV_END" >> $D/run.log; fi
