#!/bin/bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
OUT=/workspace/scratch/rpy_20261214/smoke_hold
$PY -B -m worldmodel.planner.cycle plan configs/loosen_hold.json data/20261208_group_16_clumps_2000 data/20261212_cycle_extend_starts $OUT contact_rpyb
$PY -B -m worldmodel.planner.cycle run configs/site_server.json data/20261208_group_16_clumps_2000 $OUT 3 0:g0001,0:g0009,0:g0013
echo HOLD_SMOKE_DONE
