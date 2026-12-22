#!/usr/bin/env bash
# Stops campaign C. Default (drain): running jobs finish, no new job starts; resume with start.sh.
# With "now": also interrupts the running jobs (SIGTERM); each resumes from its last checkpoint.
cd "$(dirname "$(readlink -f "$0")")/../../.."
D=results/p3_and_or_confirmation/queue
touch $D/STOP
if [ "$1" = "now" ]; then
    pkill -TERM -f "scripts.triage_grid cell .*--out results/p3_and_or_confirmation " && \
        echo "$(date '+%F %T') INTERRUPTED (stop.sh now)" >> $D/run.log
fi
