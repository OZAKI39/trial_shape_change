#!/bin/bash
# “改动清单（第二轮）”改动 3 的训练数据（用户 12-20 同意以后跑）：把 766 条训练运行所在的那一份（data/20261218_train_runs_with_512：
# 第 38 节的 512 条和第 46 节再造的 382 条）和上一轮的 1368 个分叉（data/20261219_fork_test）汇总到一个文件夹，runs 里都是链接，
# 然后 collect、retake。哪些分叉的样本进训练不在这里定，在小网络的配置里（data.fork_training）。最后核对：新文件里不是分叉的那些行，
# 和 data/20261218_train_runs_with_512 的样本文件逐个数相同（same_old_rows.py）。
# 启动：setsid nohup bash data/20261219_run_scripts/round2/train_data.sh < /dev/null >> /workspace/scratch/round2_20261219/train_data.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OLD=data/20261218_train_runs_with_512
BOTH=data/20261219_train_runs_with_forks
echo TRAIN_DATA_START $(date -u +%FT%TZ)
mkdir -p $BOTH/runs
for FOLDER in $OLD/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $BOTH/runs/$(basename $FOLDER); done
for FOLDER in data/20261219_fork_test/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $BOTH/runs/$(basename $FOLDER); done
echo LINKED $(ls $BOTH/runs | wc -l)
taskset -c 16-31 $PY -m worldmodel.datagen.generate collect $BOTH > /workspace/scratch/round2_20261219/train_collect.log 2>&1
echo COLLECT exit $? $(date -u +%FT%TZ)
taskset -c 16-31 $PY -m worldmodel.datagen.generate retake $BOTH 16 > /workspace/scratch/round2_20261219/train_retake.log 2>&1
echo RETAKE exit $? $(date -u +%FT%TZ)
$PY data/20261219_run_scripts/round2/same_old_rows.py $OLD $BOTH
echo SAME_OLD_ROWS exit $? $(date -u +%FT%TZ)
echo TRAIN_DATA_DONE $(date -u +%FT%TZ)
