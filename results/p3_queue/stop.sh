#!/usr/bin/env bash
# Stops the P3 queue. Default (drain): the running jobs finish, no new job starts; resume with start.sh.
# With "now": also interrupts the running jobs (SIGTERM); each resumes from its last checkpoint (at most
# 120 s of work lost per job), for shutting the PC down without waiting.
cd "$(dirname "$(readlink -f "$0")")/../.."  # raiz do fl-fedtriage
D=results/p3_queue
touch $D/STOP
if [ "$1" = "now" ]; then
    pkill -TERM -f "scripts.triage_grid cell .*--out results/p3_(confirmation|mechanisms) " && \
        echo "$(date '+%F %T') INTERRUPTED (stop.sh now)" >> $D/run.log
fi
