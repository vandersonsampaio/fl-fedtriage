#!/usr/bin/env bash
# F4 prerequisites on vm3 (the F4 machine): A9 determinism (two fresh processes, |delta| = 0) and the A11 timing pilot.
exec 9>~/f4pre/lock; flock -n 9 || exit 0
cd ~/fl-fedtriage
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONHASHSEED=0 OPENBLAS_CORETYPE=Haswell ONEDNN_MAX_CPU_ISA=AVX2
PY=../fl-fedmed/venv/bin/python
O=~/f4pre/out
SYS="random gradf fedstrategist adaaggrl tars adabfl tri_all fltrust"
echo "$(date -u) A9 start"
{ for rep in 1 2; do for ds in mnist bloodmnist; do for s in $SYS; do
  echo "$PY -m scripts.triage_grid cell --dataset $ds --system $s --alpha 0.05 --attack label_flipping --seed 82 --rounds 6 --out $O/a9/r$rep --server_steps median"
done; done; done
for ds in mnist bloodmnist; do for s in gradf fedstrategist adaaggrl tars adabfl tri_all fltrust; do
  echo "$PY -m scripts.triage_grid cell --dataset $ds --system $s --alpha 0.05 --attack label_flipping --seed 82 --rounds 6 --out $O/a9/native"
done; done; } > ~/f4pre/a9_jobs.txt
xargs -P 4 -I{} bash -c '{} > /dev/null 2>> ~/f4pre/a9_err.log || echo "FAIL {}" >> ~/f4pre/fail.log' < ~/f4pre/a9_jobs.txt
echo "$(date -u) A9 end"
echo "$(date -u) A11 start"
for ds in mnist bloodmnist; do for s in $SYS; do
  echo "$PY -m scripts.triage_grid cell --dataset $ds --system $s --alpha 0.1 --attack sign_flipping --seed 82 --rounds 10 --out $O/a11 --server_steps median"
done; done > ~/f4pre/a11_jobs.txt
xargs -P 4 -I{} bash -c '{} > /dev/null 2>> ~/f4pre/a11_err.log || echo "FAIL {}" >> ~/f4pre/fail.log' < ~/f4pre/a11_jobs.txt
echo "$(date -u) A11 end"
echo F4PRE_END
