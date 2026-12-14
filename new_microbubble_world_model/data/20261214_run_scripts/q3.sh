#!/bin/bash
# 2026-12-14 第三份排队：弄松和点形声阱交替（方案 3b 的近似），四种阻力算法。和 q2 同时跑时少开几份。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
mkdir -p data/20261214_loosen_hold
for LAW in contact_rpyb contact_rpy contact_body body; do
  OUT=data/20261214_loosen_hold/$LAW
  WORKERS=8
  grep -q Q2_DONE /workspace/scratch/rpy_20261214/q2.log && WORKERS=15
  $PY -m worldmodel.planner.cycle plan configs/loosen_hold.json $DATA data/20261212_cycle_extend_starts $OUT $LAW
  $PY -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT $WORKERS
  echo HOLD_DONE $LAW
done
echo Q3_DONE
