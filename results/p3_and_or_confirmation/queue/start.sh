#!/usr/bin/env bash
# Starts (or resumes) campaign C inside the container triage-c (vCPUs 2-7 and memory set by docker run): $1 parallel jobs (default 6), nice 19, one thread
# each. Checks the code hashes first and refuses to start on a mismatch.
# Removes STOP and runs every job of jobs.txt without an output CSV; interrupted jobs resume from their checkpoint.
# Launched by ../run_vm.sh; do not run it on the host.
cd "$(dirname "$(readlink -f "$0")")/../../.."
C=results/p3_and_or_confirmation
D=$C/queue
exec 9>$D/.lock; flock -n 9 || { echo "already running"; exit 1; }
if ! sha256sum --quiet -c $C/CODE.sha256 > $D/code_check.txt 2>&1; then
    echo "$(date '+%F %T') REFUSED: code differs from CODE.sha256 (see code_check.txt)" >> $D/run.log; exit 1
fi
rm -f $D/STOP
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p $D/logs
echo "$(date '+%F %T') START code ok pending=$(python $D/pending.py | wc -l) parallel=${1:-6}" >> $D/run.log
python $D/pending.py | xargs -P "${1:-6}" -L 1 nice -n 19 bash $D/job.sh
if [ -f $D/STOP ]; then echo "$(date '+%F %T') STOPPED (drained)" >> $D/run.log
elif [ "$(python $D/pending.py | wc -l)" -gt 0 ]; then echo "$(date '+%F %T') ENDED WITH PENDING JOBS" >> $D/run.log
else echo "$(date '+%F %T') CAMPAIGN_END" >> $D/run.log; fi
