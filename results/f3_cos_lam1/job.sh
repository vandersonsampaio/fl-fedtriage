#!/usr/bin/env bash
# one F3 cos_bin lambda=1 job: $1 = job number, rest = command. If results/f3_cos_lam1/STOP exists, the job is not
# started (drain: running jobs finish, no new one starts); it is not logged, so the next launch runs it.
cd /home/notebook/workspace-personal/fl-fedtriage
D=results/f3_cos_lam1
[ -f $D/STOP ] && exit 0
n=$1; shift
a=$(date +%s)
"$@" > $D/logs/job_$n.log 2>&1
rc=$?
echo "$(date '+%F %T') job $n rc=$rc $(( $(date +%s) - a ))s" >> $D/run.log
