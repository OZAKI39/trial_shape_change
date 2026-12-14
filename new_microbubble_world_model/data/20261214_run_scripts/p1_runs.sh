#!/bin/bash
# 问题一：声阱挪一下（T2）+ 压实的团在声阱下的对照（五种算法依次算）
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
DATA=data/20261208_group_16_clumps_2000
$PY -B -W error::RuntimeWarning -m worldmodel.planner.drag run configs/site_server.json $DATA data/20261214_drag_rpy 15
echo DRAG_DONE
for LAW in contact_rpy rpy body contact_body contact_rpy_fine; do
  OUT=data/20261214_trap_rpy/$LAW
  mkdir -p data/20261214_trap_rpy
  $PY -B -W error::RuntimeWarning -m worldmodel.planner.trap plan configs/trap_rpy.json configs/site_server.json $DATA data/20261211_follow_test $OUT $LAW
  $PY -B -W error::RuntimeWarning -m worldmodel.planner.trap run configs/site_server.json $DATA $OUT 15
  $PY -B -W error::RuntimeWarning -m worldmodel.planner.pairs measure $DATA $OUT
  echo TRAP_DONE $LAW
done
echo RUNS_DONE
