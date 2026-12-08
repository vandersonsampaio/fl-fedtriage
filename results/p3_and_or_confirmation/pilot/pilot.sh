#!/usr/bin/env bash
# Machine pilot (development seed 72, not analysed for H1): the four arms on both datasets in one cell
# (gaussian_noise, alpha 0.1), 40 rounds, each job run twice into run1/ and run2/, 6 at a time, with the
# environment of the queue. Then pilot_compare.py checks that the two runs are identical and reports the time per round.
cd "$(dirname "$(readlink -f "$0")")/../../.."
P=results/p3_and_or_confirmation/pilot
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p $P/logs
for run in run1 run2; do
  for ds in bloodmnist mnist; do
    for sys in tri_all tri_all_lam1 tri_any tri_any_lam1; do
      echo "python -m scripts.triage_grid cell --dataset $ds --system $sys --alpha 0.1 --attack gaussian_noise --seed 72 --rounds 40 --out $P/$run --model logistic --instrument"
    done
  done
done > $P/pilot_jobs.txt
start=$(date +%s)
nl -ba $P/pilot_jobs.txt | xargs -P 6 -L 1 bash -c 'n=$0; a=$(date +%s); nice -n 19 "$@" > '"$P"'/logs/pilot_$n.log 2>&1; echo "job $n rc=$? $(( $(date +%s) - a ))s $*"' >> $P/pilot_times.txt
echo "wall $(( $(date +%s) - start ))s" >> $P/pilot_times.txt
python $P/pilot_compare.py | tee $P/pilot.txt
