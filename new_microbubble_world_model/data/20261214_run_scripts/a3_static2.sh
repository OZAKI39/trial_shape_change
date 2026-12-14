#!/bin/bash
# A3 不走时间步的核对重算一遍（头一遍里“严格按不变形的一块算”的角速度符号写反了，数的大小不受影响）
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
mv data/20261214_adjust_turn_static /workspace/scratch/adjust_20261214/turn_static_wrong_sign
/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning -m worldmodel.planner.flow turn configs/flow_test.json configs/site_server.json data/20261214_adjust_turn_static
echo STATIC_DONE
