#!/usr/bin/env bash
# One P3 job: $1 = job number, rest = command. If results/p3_queue/STOP exists, the job is not started (drain:
# running jobs finish, no new one starts); it is not logged, so the next launch runs it.
cd "$(dirname "$(readlink -f "$0")")/../.."  # raiz do fl-fedtriage
D=results/p3_queue
[ -f $D/STOP ] && exit 0
n=$1; shift
a=$(date +%s)
"$@" > $D/logs/job_$n.log 2>&1
rc=$?
echo "$(date '+%F %T') job $n rc=$rc $(( $(date +%s) - a ))s" >> $D/run.log
