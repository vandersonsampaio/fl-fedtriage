#!/usr/bin/env bash
# Starts (or resumes) the P3 queue (campaign B, results/p3_confirmation, then campaign A, results/p3_mechanisms)
# on the PC with $1 parallel jobs (default 8), each with OMP_NUM_THREADS=2, the environment of the F3 runs, which
# the reproduction test needs to hold. Removes STOP and runs every job of jobs.txt without an output CSV;
# interrupted jobs (stop.sh, kill, shutdown) resume from their checkpoint (<out>/ckpt/, saved every 120 s).
# Detached use: setsid nohup bash results/p3_queue/start.sh 8 > /dev/null 2>&1 &
cd "$(dirname "$(readlink -f "$0")")/../.."  # raiz do fl-fedtriage
D=results/p3_queue
exec 9>$D/.lock; flock -n 9 || { echo "already running"; exit 1; }
rm -f $D/STOP
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p $D/logs
echo "$(date '+%F %T') START code $(git rev-parse --short HEAD) dirty=$(git status --porcelain src scripts | wc -l) pending=$(venv/bin/python $D/pending.py | wc -l)" >> $D/run.log
venv/bin/python $D/pending.py | xargs -P "${1:-8}" -L 1 nice -n 19 bash $D/job.sh
if [ -f $D/STOP ]; then echo "$(date '+%F %T') STOPPED (drained)" >> $D/run.log
elif [ "$(venv/bin/python $D/pending.py | wc -l)" -gt 0 ]; then echo "$(date '+%F %T') ENDED WITH PENDING JOBS" >> $D/run.log
else echo "$(date '+%F %T') P3_END" >> $D/run.log; fi
