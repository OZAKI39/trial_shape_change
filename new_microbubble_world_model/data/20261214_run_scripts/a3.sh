#!/bin/bash
# 2026-12-14 调整清单 A3（整块转动）接进仿真器以后的核对：不走时间步的六项、不出声的对照、“声阱转向”测试（两种算法各一遍）。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
STARTS=data/20261212_cycle_extend_starts
# 不走时间步（一个进程，和下面的同时算）
( $PY -m worldmodel.planner.flow turn configs/flow_test.json configs/site_server.json data/20261214_adjust_turn_static; echo STATIC_DONE ) > /workspace/scratch/adjust_20261214/a3_static.log 2>&1 &
# 不出声的对照：6 个压实的起点，一步，转动也按整块算
OUT=data/20261214_adjust_silent/contact_rpybt_adh0
$PY -m worldmodel.planner.cycle plan configs/loosen_node.json $DATA $STARTS $OUT contact_rpybt_adh0
$PY -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT 6 0:g0002,1:g0002,2:g0002,3:g0002,4:g0002,5:g0002
echo SILENT_DONE
# 声阱转向：两种算法同时算
turn_law() {
  OUT=data/20261214_adjust_turn/$1
  $PY -m worldmodel.planner.trap plan configs/trap_turn.json configs/site_server.json $DATA data/20261211_follow_test $OUT $1
  $PY -m worldmodel.planner.trap run configs/site_server.json $DATA $OUT 7
  $PY -m worldmodel.planner.pairs measure $DATA $OUT
  echo TURN_DONE $1
}
turn_law contact_rpyb_adh0 > /workspace/scratch/adjust_20261214/a3_turn_rpyb.log 2>&1 &
turn_law contact_rpybt_adh0 > /workspace/scratch/adjust_20261214/a3_turn_rpybt.log 2>&1 &
wait
echo A3_DONE
