#!/bin/bash
# README 第 51 节（用户 12-20 同意以后跑）：搬运的四个方向在一套起点上各走 6 步（configs/new_action_forks.json）。先把起点和做法列成清单
# （fork_states moves），再成批跑分叉（generate forks：earlier 那一套会先把 92 个起点重算到分叉那一步，存档放在 OUT/prefix/），最后汇总样本。
# 用法（在本工程根目录）：bash data/20261220_run_scripts/new_action_forks.sh OUT START_SET WORKERS
#   START_SET = earlier（第 48 节的 96 个起点）、large_130、large_160（第 49 节的大团靶子）。
# 启动：setsid nohup bash data/20261220_run_scripts/new_action_forks.sh data/20261220_new_action_forks earlier 20 < /dev/null >> /workspace/scratch/round4_20261220/new_action_forks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=$1
L=/workspace/scratch/round4_20261220
mkdir -p $L $OUT
echo "BATCH_START $OUT $2 $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states moves configs/new_action_forks.json $2 $OUT/FORK_STATES.json
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES.json $OUT $3 >> $L/forks_$(basename $OUT).log 2>&1
echo "FORKS exit $? finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_$(basename $OUT).log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 8 > $L/retake_$(basename $OUT).log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
echo "BATCH_DONE $OUT $(date -u +%FT%TZ)"
