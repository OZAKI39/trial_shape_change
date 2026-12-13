#!/bin/bash
# “团的大小”测试的头一批（72 次）算完、机器空下来以后计时（configs/size_timing.json）
cd /workspace/new_microbubble_world_model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
while pgrep -f "[w]orldmodel.planner.cycle run" > /dev/null; do sleep 15; done
echo FIRST_BATCH_DONE; date -u
$PY -m worldmodel.planner.size timing configs/size_timing.json configs/site_server.json data/20261213_size_starts data/20261213_size_timing one_thread > /workspace/scratch/size_test_20261213/timing.log 2>&1
date -u
echo FINISHED
