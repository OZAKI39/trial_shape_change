#!/bin/bash
# README 第 51 节（用户 12-20 同意以后跑）：造 4 个只用来检验的 130 微米大团起点（configs/large_targets.json 里 role = test_start 的，
# 清单里第 16–19 个；generate target，四个同时造），在它们上面把第 48 节的 14 种声阱和搬运的四个方向各走 6 步（两份清单，分叉都写在
# 同一个文件夹里），再汇总样本。这些分叉不进训练。接着跑已有的大团起点上搬运的四个方向（new_action_forks.sh large_130、large_160）。
# 启动：setsid nohup bash data/20261220_run_scripts/test_starts.sh 8 < /dev/null >> /workspace/scratch/round4_20261220/test_starts.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261220_large_test_starts
L=/workspace/scratch/round4_20261220
mkdir -p $L $OUT
echo "TEST_STARTS_START $(date -u +%FT%TZ)"
for INDEX in 16 17 18 19; do
    $PY -m worldmodel.datagen.generate target configs/site_server.json configs/large_targets.json $OUT $INDEX > $L/target_$INDEX.log 2>&1 &
done
wait
echo "TARGETS made $(ls $OUT/prefix/*/PREFIX.json | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states targets configs/large_targets.json $OUT $OUT/FORK_STATES.json test_start
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES.json $OUT $1 >> $L/forks_test_starts.log 2>&1
$PY -m worldmodel.planner.fork_states moves configs/new_action_forks.json test_130 $OUT/FORK_STATES_new_actions.json
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES_new_actions.json $OUT $1 >> $L/forks_test_starts.log 2>&1
echo "FORKS finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_test_starts.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 8 > $L/retake_test_starts.log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
bash data/20261220_run_scripts/new_action_forks.sh data/20261220_new_action_forks_large_130 large_130 $1
bash data/20261220_run_scripts/new_action_forks.sh data/20261220_new_action_forks_large_160 large_160 $1
echo "TEST_STARTS_DONE $(date -u +%FT%TZ)"
