#!/usr/bin/env bash
# Starts (or resumes) the cos_bin lambda = 1 grid on the PC with $1 parallel jobs (default 7), each with OMP_NUM_THREADS=2,
# the environment of the F3 runs (results/f3_confirmation/logs/jobs/*.sh), which the F3 runs need to reproduce
# bit for bit. Removes STOP and runs every job of jobs.txt without an output CSV; interrupted jobs resume from
# their checkpoint (f3_cos_lam1/ckpt/). Detached use: setsid nohup bash results/f3_cos_lam1/start.sh 7 &
cd /home/notebook/workspace-personal/fl-fedtriage
D=results/f3_cos_lam1
exec 9>$D/.lock; flock -n 9 || { echo "already running"; exit 1; }
rm -f $D/STOP
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p $D/logs
echo "$(date '+%F %T') START code $(git rev-parse --short HEAD) dirty=$(git status --porcelain src scripts | wc -l) pending=$(venv/bin/python $D/pending.py | wc -l)" >> $D/run.log
venv/bin/python $D/pending.py | xargs -P "${1:-7}" -L 1 nice -n 19 bash $D/job.sh
if [ -f $D/STOP ]; then echo "$(date '+%F %T') STOPPED (drained)" >> $D/run.log
else echo "$(date '+%F %T') F3COSLAM1_END" >> $D/run.log; fi
