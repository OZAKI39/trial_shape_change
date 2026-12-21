#!/bin/bash
# README 第 52 节，改动 4 的第 1 步（用户同意以后跑）：再造 8 个进训练的 130 微米大团起点（configs/large_targets.json 里 role = train_start 的，
# 清单里第 20–27 个；generate target，八个同时造），列成起点的清单。清单的 check 里列出大小出了这一档范围的、照长的造却不够长的起点：
# 有的话照第 49 节的规则换编号重造，没有再接着跑 picked_forks.sh。
# 启动：setsid nohup bash data/20261220_run_scripts/round4/train_starts.sh < /dev/null >> /workspace/scratch/round4b_20261220/train_starts.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261220_large_train_starts
L=/workspace/scratch/round4b_20261220
mkdir -p $L $OUT
echo "TRAIN_STARTS_START $(date -u +%FT%TZ)"
for INDEX in 20 21 22 23 24 25 26 27; do
    $PY -m worldmodel.datagen.generate target configs/site_server.json configs/large_targets.json $OUT $INDEX > $L/target_$INDEX.log 2>&1 &
done
wait
echo "TARGETS made $(ls $OUT/prefix/*/PREFIX.json | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states targets configs/large_targets.json $OUT $OUT/FORK_STATES.json train_start
echo "TRAIN_STARTS_DONE $(date -u +%FT%TZ)"
