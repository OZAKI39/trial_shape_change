#!/bin/bash
# README 第 51 节的闭环检验（训练完以后跑）：全部候选都放开，起点是 4 个训练里没见过的 130 微米大团（data/20261220_large_test_starts）。
# 用法（在本工程根目录）：bash data/20261220_run_scripts/closed_loop_all.sh CONFIG OUT WORKERS
#   CONFIG = configs/closed_loop_all_candidates.json（默认模型）或 configs/closed_loop_all_candidates_new_actions.json（这一轮检验用的版本）。
# 第 52 节的闭环（控制器只用一条界线）也用这个脚本，同样的 4 个起点：CONFIG = configs/closed_loop_expected.json 或 configs/closed_loop_expected_params.json，
#   各步的命令见 data/20261220_run_scripts/round4/README.txt。
# 启动：setsid nohup bash data/20261220_run_scripts/closed_loop_all.sh configs/closed_loop_all_candidates.json data/20261220_closed_loop_all_candidates 12 < /dev/null >> /workspace/scratch/round4_20261220/closed_loop_all.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=$2
mkdir -p $OUT
echo "CLOSED_LOOP_START $1 $OUT $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.closed_loop tasks $1 data/20261220_large_test_starts/FORK_STATES.json $OUT
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json $1 $OUT $3 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect $1 $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
echo "CLOSED_LOOP_DONE $OUT $(date -u +%FT%TZ)"
