#!/usr/bin/env bash
# Host-side control of campaign C on the VM. Every run happens in the container triage-c (image triage-c:1, built
# from env/), limited to vCPUs 2-7 and 20 GB, with /root/fl-triage mounted at /work; vCPUs 0-1 stay with the
# services the VM hosts. Usage, from /root/fl-triage:
#   bash results/p3_and_or_confirmation/run_vm.sh build | pilot | start | stop | stop-now | status
cd "$(dirname "$(readlink -f "$0")")/../.."
C=results/p3_and_or_confirmation
LIMITS=(--cpuset-cpus=2-7 --memory=20g -v "$PWD":/work -w /work)
case "$1" in
    build) docker build -t triage-c:1 $C/env && docker run --rm triage-c:1 cat /freeze.txt > $C/env/freeze_vm.txt ;;
    pilot) docker run --rm --name triage-c-pilot "${LIMITS[@]}" triage-c:1 bash $C/pilot/pilot.sh ;;
    start) docker run -d --rm --name triage-c "${LIMITS[@]}" triage-c:1 bash $C/queue/start.sh 6 ;;
    stop) touch $C/queue/STOP ;;
    stop-now) docker exec triage-c bash $C/queue/stop.sh now ;;
    status) docker run --rm "${LIMITS[@]}" triage-c:1 bash $C/queue/status.sh; docker ps --filter name=triage-c --format '{{.Names}} {{.Status}}' ;;
    *) echo "usage: $0 build|pilot|start|stop|stop-now|status"; exit 2 ;;
esac
