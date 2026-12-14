#!/bin/bash
# 2026-12-14 第六份排队的前一半：现状（整团阻力）下的两轮“弄松配点形声阱”（交替、同时出）。这两轮不走“粘成一块”那段程序，改它的时候可以先算。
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
loosen hold body
loosen both body
echo Q6A_DONE
