#!/bin/bash
# 2026-12-14 第五份排队：“粘在一起的粒子算一块”加上“壁顶住的力不带起水流”以后，受影响的测试重算；再补现状、只做 1a 两种算法的对照。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
STARTS=data/20261212_cycle_extend_starts
loosen() {   # $1 = 设置的名字（node / hold / both），$2 = 算法
  OUT=data/20261214_loosen_$1/$2
  $PY -m worldmodel.planner.cycle plan configs/loosen_$1.json $DATA $STARTS $OUT $2
  $PY -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT 15
  echo LOOSEN_DONE $1 $2
}
trap_law() {
  OUT=data/20261214_trap_rpy/$1
  $PY -m worldmodel.planner.trap plan configs/trap_rpy.json configs/site_server.json $DATA data/20261211_follow_test $OUT $1
  $PY -m worldmodel.planner.trap run configs/site_server.json $DATA $OUT 15
  $PY -m worldmodel.planner.pairs measure $DATA $OUT
  echo TRAP_DONE $1
}
mkdir -p data/20261214_loosen_both
# 不走时间步的核对（一个进程，和下面的同时算）
( $PY -m worldmodel.planner.flow speeds configs/flow_test.json configs/site_server.json data/20261214_flow_checks \
  && $PY -m worldmodel.planner.flow detach configs/flow_test.json configs/site_server.json data/20261214_flow_checks \
  && $PY -m worldmodel.planner.flow switching configs/flow_test.json configs/site_server.json data/20261214_flow_checks; echo FLOW_DONE ) > /workspace/scratch/rpy_20261214/q5_flow.log 2>&1 &
loosen hold contact_rpyb
loosen node contact_rpyb
loosen both contact_rpyb
trap_law contact_rpyb
$PY -m worldmodel.planner.drag plan configs/drag_rpyb.json configs/site_server.json $DATA data/20261212_cycle_extend data/20261214_drag_rpyb
$PY -m worldmodel.planner.drag run configs/site_server.json $DATA data/20261214_drag_rpyb 15
echo DRAG_DONE
trap_law contact_body
trap_law body
loosen hold body
loosen both body
trap_law contact_rpyb_fine
wait
echo Q5_DONE
