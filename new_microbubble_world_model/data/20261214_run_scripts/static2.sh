#!/bin/bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
rm -r /workspace/new_microbubble_world_model/data/20261214_flow_speeds
$PY -m worldmodel.planner.flow speeds configs/flow_test.json configs/site_server.json data/20261214_flow_speeds
$PY -m worldmodel.planner.flow detach configs/flow_test.json configs/site_server.json data/20261214_flow_speeds
echo STATIC2_DONE
