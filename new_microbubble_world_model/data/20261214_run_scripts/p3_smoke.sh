#!/bin/bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
DATA=data/20261208_group_16_clumps_2000
OUT=/workspace/scratch/rpy_20261214/smoke_loosen
rm -rf /workspace/scratch/rpy_20261214/smoke_loosen
$PY -B -W error::RuntimeWarning -m worldmodel.planner.cycle plan configs/loosen_node.json $DATA data/20261212_cycle_extend_starts $OUT contact_rpy
$PY -B -W error::RuntimeWarning -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT 2 0:g0003,0:g0000
echo SMOKE_DONE
