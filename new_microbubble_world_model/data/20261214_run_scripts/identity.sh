#!/bin/bash
# 开关关着时和改动前逐位相同的核对：同一份活各算一遍（$1 = old 或 new），再由 identity_compare.py 比
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
W=/workspace/scratch/rpy_20261214/identity
S=data/20261213_size_starts
for law in body each; do
  $PY -m worldmodel.planner.cycle plan $W/identity_$law.json $S $S $W/$1_$law > $W/$1_$law.log 2>&1
  $PY -m worldmodel.planner.cycle run configs/site_server.json $S $W/$1_$law 1 0:g0000 >> $W/$1_$law.log 2>&1
  tail -n 1 $W/$1_$law.log
done
