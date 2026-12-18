#!/bin/bash
# One step owning the whole allocation; one collect.py worker per MIG slice, half the CPUs each.
W=/mnt/vast-nhr/projects/nib00021/caglar/results/depth_budget
source $W/env.sh
mapfile -t U < <(nvidia-smi -L | grep -oE "MIG-[0-9a-f-]+")
mapfile -t C < <(taskset -pc $$ | sed 's/.*: //' | tr ',' '\n')
echo "slices: ${U[*]}; cpus: $(taskset -pc $$)"
N=${#U[@]}
for w in $(seq 0 $((N-1))); do
  CUDA_VISIBLE_DEVICES=${U[$w]} OMP_NUM_THREADS=8 \
    .venv-cu126/bin/python scripts/depth_budget/collect.py --jobs $W/jobs.txt --out $W \
    --n-images ${N_IMAGES:-4096} --batch 64 --worker $w --n-workers $N > $W/logs/worker$w.log 2>&1 &
done
wait
