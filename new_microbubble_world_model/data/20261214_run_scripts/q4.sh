#!/bin/bash
# 2026-12-14 第四份排队：声阱稳住、同时弄松（方案 3b 的正式做法，两个音调的声力相加），三种阻力算法。等 q3 算完再开始。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
until grep -q Q3_DONE /workspace/scratch/rpy_20261214/q3.log; do sleep 20; done
mkdir -p data/20261214_loosen_both
for LAW in contact_rpyb body contact_rpy; do
  OUT=data/20261214_loosen_both/$LAW
  WORKERS=8
  grep -q Q2_DONE /workspace/scratch/rpy_20261214/q2.log && WORKERS=15
  $PY -m worldmodel.planner.cycle plan configs/loosen_both.json $DATA data/20261212_cycle_extend_starts $OUT $LAW
  $PY -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT $WORKERS
  echo BOTH_DONE $LAW
done
echo Q4_DONE
