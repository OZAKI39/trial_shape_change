#!/bin/bash
# README 第 51 节的训练数据（用户 12-20 同意以后跑）：把下面这些运行汇总到一个文件夹（runs 里都是链接），然后 collect、retake：
#   766 条训练运行所在的那一份（data/20261218_train_runs_with_512）；第 48 节的 1368 个分叉（data/20261219_fork_test）；
#   第 49 节大团靶子正式用的 98 个分叉（data/20261219_large_targets_both_tiers：130 微米一档 64 个泡一个粒子、160 微米一档）；
#   第 50 节 8 种搬运做法的 32 个分叉（data/20261220_transport_forks）；这一轮搬运四个方向的分叉（96 个起点的 384 个、大团靶子的 28 个）。
# 新造的 4 个检验用起点的分叉（data/20261220_large_test_starts）不放进来。哪些分叉的样本进训练不在这里定，在小网络的配置里（data.fork_training）。
# 最后核对：新文件里不是分叉的那些行，和 data/20261218_train_runs_with_512 的样本文件逐个数相同（第 49 节的 same_old_rows.py）。
# 启动：setsid nohup bash data/20261220_run_scripts/train_data.sh < /dev/null >> /workspace/scratch/round4_20261220/train_data.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OLD=data/20261218_train_runs_with_512
ALL=data/20261220_train_runs_with_new_forks
L=/workspace/scratch/round4_20261220
echo TRAIN_DATA_START $(date -u +%FT%TZ)
mkdir -p $ALL/runs
for SOURCE in $OLD data/20261219_fork_test data/20261219_large_targets_both_tiers data/20261220_transport_forks data/20261220_new_action_forks \
              data/20261220_new_action_forks_large_130 data/20261220_new_action_forks_large_160; do
    for FOLDER in $SOURCE/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $ALL/runs/$(basename $FOLDER); done
    echo "LINKED $SOURCE total $(ls $ALL/runs | wc -l)"
done
taskset -c 16-31 $PY -m worldmodel.datagen.generate collect $ALL > $L/train_collect.log 2>&1
echo COLLECT exit $? $(date -u +%FT%TZ)
taskset -c 16-31 $PY -m worldmodel.datagen.generate retake $ALL 16 > $L/train_retake.log 2>&1
echo RETAKE exit $? $(date -u +%FT%TZ)
$PY data/20261219_run_scripts/round2/same_old_rows.py $OLD $ALL
echo SAME_OLD_ROWS exit $? $(date -u +%FT%TZ)
echo TRAIN_DATA_DONE $(date -u +%FT%TZ)
