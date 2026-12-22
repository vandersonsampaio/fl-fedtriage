#!/usr/bin/env bash
# Control of the queue from the VM's host: bash results/cnn_confirmation/run_vm.sh start | stop | status
# The container uses vCPUs 2-7; vCPUs 0-1 stay with the other services of the machine.
cd "$(dirname "$(readlink -f "$0")")/../.."
D=results/cnn_confirmation/queue
case "$1" in
    start) docker run -d --rm --name triage-cnn --cpuset-cpus=2-7 --memory=20g -v "$PWD":/work -w /work triage-c:1 bash $D/start.sh 6 ;;
    stop) touch $D/STOP ;;
    status) echo "done $(find results/cnn_confirmation/raw -name '*.csv' 2>/dev/null | wc -l)/$(grep -c . results/cnn_confirmation/jobs.txt), failed $(grep -E 'rc=[0-9]+' $D/run.log | grep -vc 'rc=0 ')"
            tail -n 3 $D/run.log; docker ps --filter name=triage-cnn --format '{{.Names}} {{.Status}}' ;;
    *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac
