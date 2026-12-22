#!/usr/bin/env bash
cd /home/notebook/workspace-personal/fl-fedtriage
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p results/p3_mechanisms/repro/logs
n=0; while read -r line; do n=$((n+1)); echo "$n $line"; done < results/p3_mechanisms/repro/jobs.txt |
  xargs -P 10 -L 1 bash -c 'n=$0; nice -n 19 venv/bin/python -m scripts.triage_grid cell --model logistic "$@" > results/p3_mechanisms/repro/logs/job_$n.log 2>&1; echo "job $n rc=$?"'
echo REPRO_END
