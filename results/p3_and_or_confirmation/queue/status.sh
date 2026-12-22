#!/usr/bin/env bash
# Progress of campaign C: done / total, running jobs, failures, load, last lines of run.log.
cd "$(dirname "$(readlink -f "$0")")/../../.."
D=results/p3_and_or_confirmation/queue
total=$(grep -c . results/p3_and_or_confirmation/jobs.txt); pending=$(python $D/pending.py | wc -l)
echo "done $((total - pending)) / $total; running $(pgrep -fc 'scripts.triage_grid cell .*--out results/p3_and_or_confirmation'); failed $(grep -c 'rc=[1-9]' $D/run.log 2>/dev/null)"
[ -f $D/STOP ] && echo "STOP present (draining or stopped)"
uptime
tail -3 $D/run.log 2>/dev/null
