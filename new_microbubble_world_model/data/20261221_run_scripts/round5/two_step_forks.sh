#!/bin/bash
# README 第 53 节，改动 3（台阶二）的数据（造好 8 个新起点以后跑，data/20261220_run_scripts/round4/train_starts.sh）：
# 12 个进训练的 130 微米大团起点各算 48 个“先压一步、再开点形”的分叉（每个 2 步，候选 63–110；configs/two_step_forks.json），8 个新起点另算搬运的
# 四个方向（每个 6 步，候选 23–26；configs/new_action_forks.json 的 train_130），一共 608 个分叉；汇总成样本，再和原来的训练数据汇总到一个新文件夹
# （runs 里都是链接），collect、retake，核对不是分叉的那些行和 data/20261218_train_runs_with_512 逐个数相同。
# 用法（在本工程根目录）：bash data/20261221_run_scripts/round5/two_step_forks.sh WORKERS
# 启动：setsid nohup bash data/20261221_run_scripts/round5/two_step_forks.sh 20 < /dev/null >> /workspace/scratch/round5_20261221/two_step_forks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261221_two_step_forks
OLD=data/20261220_train_runs_with_new_forks
ALL=data/20261221_train_runs_with_two_step_forks
L=/workspace/scratch/round5_20261221
mkdir -p $L $OUT
echo "TWO_STEP_FORKS_START $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states moves configs/two_step_forks.json new_130 $OUT/FORKS_two_step_new.json
$PY -m worldmodel.planner.fork_states moves configs/two_step_forks.json earlier_130 $OUT/FORKS_two_step_earlier.json
$PY -m worldmodel.planner.fork_states moves configs/new_action_forks.json train_130 $OUT/FORKS_transport_new.json
for LIST in $OUT/FORKS_two_step_new.json $OUT/FORKS_two_step_earlier.json $OUT/FORKS_transport_new.json; do
    $PY -m worldmodel.datagen.generate forks configs/site_server.json $LIST $OUT $1 >> $L/forks_two_step.log 2>&1
    echo "FORKS $LIST finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
done
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_two_step.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 16 > $L/retake_two_step.log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
mkdir -p $ALL/runs
for SOURCE in $OLD $OUT; do
    for FOLDER in $SOURCE/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $ALL/runs/$(basename $FOLDER); done
    echo "LINKED $SOURCE total $(ls $ALL/runs | wc -l)"
done
taskset -c 0-15 $PY -m worldmodel.datagen.generate collect $ALL > $L/train_collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
taskset -c 0-15 $PY -m worldmodel.datagen.generate retake $ALL 16 > $L/train_retake.log 2>&1
echo "RETAKE exit $? $(date -u +%FT%TZ)"
$PY data/20261219_run_scripts/round2/same_old_rows.py data/20261218_train_runs_with_512 $ALL
echo "SAME_OLD_ROWS exit $? $(date -u +%FT%TZ)"
echo "TWO_STEP_FORKS_DONE $(date -u +%FT%TZ)"
