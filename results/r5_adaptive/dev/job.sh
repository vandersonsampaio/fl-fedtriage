#!/usr/bin/env bash
# one R5 dev job: $1 = job number, rest = command. If results/r5_adaptive/dev/STOP exists, the job is not
# started (drain: running jobs finish, no new one starts); it is not logged, so the next launch runs it.
cd /home/notebook/workspace-personal/fl-fedtriage
D=results/r5_adaptive/dev
[ -f $D/STOP ] && exit 0
n=$1; shift
a=$(date +%s)
"$@" > $D/logs/job_$n.log 2>&1
rc=$?
echo "$(date '+%F %T') job $n rc=$rc $(( $(date +%s) - a ))s" >> $D/run.log
