#!/bin/bash
# 第九轮（小改动）：用新的默认配置（搬运的提前量自动调、下限 10 微米；搬运任务的步数上限 20）跑一遍闭环，16 条任务，12 条同时做；
# 跑完和第 56 节提前量自动调的那一遍（上限 12 步）核对，并出要报的数。
cd /workspace/new_microbubble_world_model || exit 1
md5sum configs/closed_loop_expected.json worldmodel/planner/closed_loop.py
bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_lead_20_steps 12 1 10
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
/workspace/envs/worldmodel_torch/bin/python -B data/20261222_run_scripts/round9/against_lead.py data/20261222_closed_loop_lead_20_steps data/20261222_closed_loop_lead data/20261222_closed_loop_lead_20_steps/STEPS.json
echo "AGAINST exit $? $(date -u +%FT%TZ)"
echo "ALL_DONE $(date -u +%FT%TZ)"
