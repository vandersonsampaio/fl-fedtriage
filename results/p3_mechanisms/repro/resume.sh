#!/usr/bin/env bash
# Checkpoint-and-resume check of one instrumented job: interrupted after round 15, then resumed.
cd /home/notebook/workspace-personal/fl-fedtriage
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3
CMD="venv/bin/python -m scripts.triage_grid cell --model logistic --dataset mnist --system tri_any_lam1 --alpha 0.5 --attack sign_flipping --seed 66 --rounds 40 --out results/p3_mechanisms/repro/resume --instrument"
TRIAGE_CKPT_EVERY_SEC=0 TRIAGE_CKPT_STOP_AFTER=15 $CMD > results/p3_mechanisms/repro/logs/resume_1.log 2>&1; echo "first rc=$?"
$CMD > results/p3_mechanisms/repro/logs/resume_2.log 2>&1; echo "resume rc=$?"
