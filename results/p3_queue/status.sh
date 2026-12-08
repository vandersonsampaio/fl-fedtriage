#!/usr/bin/env bash
# Progress of the P3 queue: done / total, running jobs, failures, last lines of run.log.
cd "$(dirname "$(readlink -f "$0")")/../.."  # raiz do fl-fedtriage
D=results/p3_queue
total=$(grep -c . $D/jobs.txt); pending=$(venv/bin/python $D/pending.py | wc -l)
echo "done $((total - pending)) / $total; running $(pgrep -fc '^venv/bin/python -m scripts.triage_grid cell .*--out results/p3_') ; failed $(grep -c 'rc=[1-9]' $D/run.log 2>/dev/null)"
[ -f $D/STOP ] && echo "STOP present (draining or stopped)"
tail -3 $D/run.log 2>/dev/null
