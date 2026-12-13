#!/bin/bash
# 声力核对（configs/size_forces.json）：等 run_groups.sh 全部做完（起点都造好、计时也量完）以后，四个团各算一次
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
L=/workspace/scratch/size_test_20261213
until grep -q FINISHED $L/groups_run.log; do sleep 15; done
date -u
one() { OPENBLAS_NUM_THREADS=$2 OMP_NUM_THREADS=$2 MKL_NUM_THREADS=$2 NUMBA_NUM_THREADS=$2 $PY -m worldmodel.planner.size forces configs/size_forces.json configs/site_server.json data/20261213_size_forces $1 $2 > $L/forces_$1.log 2>&1; }
one 2000 1 &
one 10000 3 &
one 10010 3 &
one 16012 7 &
wait
date -u
echo FORCES_FINISHED
