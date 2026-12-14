#!/bin/bash
# 问题一：出题（27 个起点称一遍）+ 不走时间步的核对
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY=/workspace/envs/microbubble/bin/python
set -e
$PY -B -W error::RuntimeWarning -m worldmodel.planner.drag plan configs/drag_rpy.json configs/site_server.json data/20261208_group_16_clumps_2000 data/20261212_cycle_extend data/20261214_drag_rpy
$PY -B -W error::RuntimeWarning -m worldmodel.planner.flow speeds configs/flow_test.json configs/site_server.json data/20261214_flow_speeds
$PY -B -W error::RuntimeWarning -m worldmodel.planner.flow detach configs/flow_test.json configs/site_server.json data/20261214_flow_speeds
echo STATIC_DONE
