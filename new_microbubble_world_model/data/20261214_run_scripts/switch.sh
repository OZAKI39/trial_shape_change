#!/bin/bash
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
uptime
/workspace/envs/microbubble/bin/python -B -m worldmodel.planner.flow switching configs/flow_test.json configs/site_server.json data/20261214_flow_speeds
echo SWITCH_DONE
