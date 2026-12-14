#!/bin/bash
# 2026-12-14 调整清单 A3、A4 改完以后重做“开关关着时和改动前逐位相同”：同一份活各算一遍，再由 identity2_compare.py 比。
# $1 = 这一遍的名字（ref = 改动前的程序，turn = 改动后的程序），$2… = 算哪几种算法（body each rpyb）
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
W=/workspace/scratch/rpy_20261214/identity
S=data/20261213_size_starts
NAME=$1
shift
for law in "$@"; do
  $PY -m worldmodel.planner.cycle plan $W/identity_$law.json $S $S $W/${NAME}_$law > $W/${NAME}_$law.log 2>&1
  $PY -m worldmodel.planner.cycle run configs/site_server.json $S $W/${NAME}_$law 1 0:g0000 >> $W/${NAME}_$law.log 2>&1
  tail -n 1 $W/${NAME}_$law.log
done
echo IDENTITY2_DONE $NAME
