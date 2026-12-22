#!/usr/bin/env bash
# One job: $1 = job number, rest = command. If STOP exists the job is not started (drain) and not logged, so the
# next launch runs it.
cd "$(dirname "$(readlink -f "$0")")/../../.."
D=results/p3_and_or_confirmation/queue
[ -f $D/STOP ] && exit 0
n=$1; shift
a=$(date +%s)
"$@" > $D/logs/job_$n.log 2>&1
rc=$?
echo "$(date '+%F %T') job $n rc=$rc $(( $(date +%s) - a ))s" >> $D/run.log
