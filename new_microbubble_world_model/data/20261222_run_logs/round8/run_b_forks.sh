#!/bin/bash
# 第八轮：先重放（改动 1 的核对），都相同才跑闭环 B，再跑 144 个分叉和能力表。
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
OUT=data/20261222_closed_loop_running
mkdir -p $OUT
echo "REPLAY_START $(date -u +%FT%TZ)"
/workspace/envs/worldmodel_torch/bin/python -B -m worldmodel.planner.closed_loop replay data/20261222_closed_loop_two_stage/config.json data/20261222_closed_loop_two_stage $OUT/REPLAY.json
R=$?
echo "REPLAY exit $R $(date -u +%FT%TZ)"
[ $R -eq 0 ] || exit 1
bash data/20261222_run_scripts/round8/closed_loop_states.sh $OUT 12 2
bash data/20261222_run_scripts/round8/lead_forks.sh 28
echo "ALL_DONE $(date -u +%FT%TZ)"
