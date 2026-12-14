#!/bin/bash
# 问题三：弄松一步（T3），四种阻力算法依次算。等问题一的计算结束再开始。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
DATA=data/20261208_group_16_clumps_2000
while ! grep -q RUNS_DONE /workspace/scratch/rpy_20261214/p1_runs.log; do sleep 20; done
mkdir -p data/20261214_loosen_node
for LAW in body contact_body contact_rpy rpy; do
  OUT=data/20261214_loosen_node/$LAW
  $PY -B -W error::RuntimeWarning -m worldmodel.planner.cycle plan configs/loosen_node.json $DATA data/20261212_cycle_extend_starts $OUT $LAW
  $PY -B -W error::RuntimeWarning -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT 15
  echo LOOSEN_DONE $LAW
done
echo P3_DONE
