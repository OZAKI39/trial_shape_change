#!/bin/bash
# 2026-12-14 第二轮（小批试算之后的改动清单）：仿真器加了 open_ends、wall_strength 两个运行开关以后重做“开关不写时和改动前逐位相同”。
# 同一份活各算一遍，再由 identity3_compare.py 比。$1 = 这一遍的名字（before = 改动前的程序，after = 改动后的程序），$2… = 算哪几种算法
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
W=/workspace/scratch/round2_20261214/identity
S=data/20261213_size_starts
NAME=$1
shift
for law in "$@"; do
  $PY -m worldmodel.planner.cycle plan $W/identity_$law.json $S $S $W/${NAME}_$law > $W/${NAME}_$law.log 2>&1
  $PY -m worldmodel.planner.cycle run configs/site_server.json $S $W/${NAME}_$law 1 0:g0000 >> $W/${NAME}_$law.log 2>&1
  tail -n 1 $W/${NAME}_$law.log
done
echo IDENTITY3_DONE $NAME
