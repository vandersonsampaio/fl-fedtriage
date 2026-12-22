#!/usr/bin/env bash
# Runs, inside the container, every job of jobs.txt without an output CSV: $1 in parallel (default 6). Interrupted
# jobs resume from their checkpoint. Refuses to start when the code differs from CODE.sha256.
cd "$(dirname "$(readlink -f "$0")")/../../.."
C=results/cnn_confirmation
D=$C/queue
mkdir -p $D/logs
exec 9>$D/.lock; flock -n 9 || { echo "already running"; exit 1; }
if ! sha256sum --quiet -c $C/CODE.sha256 > $D/code_check.txt 2>&1; then
    echo "$(date '+%F %T') REFUSED: code differs from CODE.sha256" >> $D/run.log; exit 1
fi
rm -f $D/STOP
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=3
echo "$(date '+%F %T') START pending=$(python $D/pending.py | wc -l) parallel=${1:-6}" >> $D/run.log
python $D/pending.py | xargs -P "${1:-6}" -L 1 nice -n 19 bash $D/job.sh
if [ -f $D/STOP ]; then echo "$(date '+%F %T') STOPPED" >> $D/run.log
elif [ "$(python $D/pending.py | wc -l)" -gt 0 ]; then echo "$(date '+%F %T') ENDED WITH PENDING JOBS" >> $D/run.log
else echo "$(date '+%F %T') CAMPAIGN_END" >> $D/run.log; fi
