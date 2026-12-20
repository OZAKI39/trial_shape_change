#!/bin/bash
# “改动清单（第二轮）”改动 2：两档大团靶子（都是 64 个泡一个粒子）的分叉汇总到一个文件夹，给模型打分用（外推检验的 B 组）。
# runs 里是链接：130 微米一档的 56 个分叉（data/20261219_large_targets_coarse_check）和 160 微米一档的 56 个
# （data/20261219_large_targets/runs 里编号以 1600 开头的起点的分叉）；清单用 both_tiers.py 接起来；然后 collect、retake。
# 启动：bash data/20261219_run_scripts/round2/both_tiers.sh >> /workspace/scratch/round2_20261219/both_tiers.log 2>&1
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
A=data/20261219_large_targets_coarse_check
B=data/20261219_large_targets
OUT=data/20261219_large_targets_both_tiers
mkdir -p $OUT/runs
for FOLDER in $A/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $OUT/runs/$(basename $FOLDER); done
for FOLDER in $B/runs/run_*1600[0-9][0-9]; do ln -sfn $(readlink -f $FOLDER) $OUT/runs/$(basename $FOLDER); done
echo LINKED $(ls $OUT/runs | wc -l) $(date -u +%FT%TZ)
$PY data/20261219_run_scripts/round2/both_tiers.py $A/FORK_STATES.json $B/FORK_STATES.json $OUT/FORK_STATES.json
$PY -m worldmodel.datagen.generate collect $OUT > /workspace/scratch/round2_20261219/collect_both_tiers.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 16 > /workspace/scratch/round2_20261219/retake_both_tiers.log 2>&1
echo BOTH_TIERS_DONE exit $? $(date -u +%FT%TZ)
