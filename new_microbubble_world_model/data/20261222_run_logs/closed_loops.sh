#!/bin/bash
cd /workspace/new_microbubble_world_model || exit 1
echo "STAGE2_START model=models/20261222_unit_tolerance $(date -u +%FT%TZ)"
bash data/20261222_run_scripts/round6/closed_loop_depth.sh 1 models/20261222_unit_tolerance data/20261222_closed_loop_tolerance 12
bash data/20261222_run_scripts/round6/closed_loop_depth.sh 2 models/20261222_unit_tolerance data/20261222_closed_loop_ahead 12
PYTHONPATH=/workspace/new_microbubble_world_model /workspace/envs/worldmodel_torch/bin/python -B -m worldmodel.planner.closed_loop deeper configs/closed_loop_expected.json data/20261222_closed_loop_ahead data/20261222_closed_loop_tolerance data/20261222_closed_loop_ahead/AHEAD_VERSUS.json > /workspace/scratch/round6_20261222/deeper.log 2>&1
echo "DEEPER exit $? $(date -u +%FT%TZ)"
echo "STAGE2_DONE $(date -u +%FT%TZ)"
