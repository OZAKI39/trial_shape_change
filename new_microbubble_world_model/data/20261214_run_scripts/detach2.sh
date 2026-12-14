#!/bin/bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning -m worldmodel.planner.flow detach configs/flow_test.json configs/site_server.json data/20261214_flow_speeds
echo DETACH2_DONE
