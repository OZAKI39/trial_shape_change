#!/bin/bash
# 2026-12-14 第二份排队：先算“粘在一起的粒子算一块”的对照和弄松一步，再补其余几种算法。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
trap_law() {
  OUT=data/20261214_trap_rpy/$1
  $PY -m worldmodel.planner.trap plan configs/trap_rpy.json configs/site_server.json $DATA data/20261211_follow_test $OUT $1
  $PY -m worldmodel.planner.trap run configs/site_server.json $DATA $OUT 15
  $PY -m worldmodel.planner.pairs measure $DATA $OUT
  echo TRAP_DONE $1
}
loosen_law() {
  OUT=data/20261214_loosen_node/$1
  $PY -m worldmodel.planner.cycle plan configs/loosen_node.json $DATA data/20261212_cycle_extend_starts $OUT $1
  $PY -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT 15
  echo LOOSEN_DONE $1
}
mkdir -p data/20261214_trap_rpy data/20261214_loosen_node
trap_law contact_rpyb
for LAW in body contact_body contact_rpy contact_rpyb; do loosen_law $LAW; done
$PY -m worldmodel.planner.drag plan configs/drag_rpyb.json configs/site_server.json $DATA data/20261212_cycle_extend data/20261214_drag_rpyb
$PY -m worldmodel.planner.drag run configs/site_server.json $DATA data/20261214_drag_rpyb 15
echo DRAG_DONE
for LAW in rpy body contact_body rpyb contact_rpyb_fine; do trap_law $LAW; done
for LAW in rpy rpyb; do loosen_law $LAW; done
echo Q2_DONE
