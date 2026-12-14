#!/bin/bash
# 2026-12-14 第二轮（小批试算之后的改动清单）改动 2 走时间步的核对：“声阱挪一下，团多久跟上”，壁的强弱 0 / 0.5 / 1 / 1.5 各算一遍。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
$PY -m worldmodel.planner.drag plan configs/drag_wall.json configs/site_server.json $DATA data/20261212_cycle_extend data/20261214_round2_drag_wall
$PY -m worldmodel.planner.drag run configs/site_server.json $DATA data/20261214_round2_drag_wall 15
echo DRAG_WALL_DONE
