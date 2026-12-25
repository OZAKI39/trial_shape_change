#!/bin/bash
# README 第 62 节，改动点 3：把 480 条闭环任务的每一步并进训练集，从默认模型接着训三个种子（做法同第 53 节的 C），算四条判据，
# 再让新模型把确认考试里执行过的动作重答一遍（过关线 12-2 用）。
#   1. as_forks：data/20261225_closed_loop_off_centre 里做完的任务当成读档分叉（候选号 123 起）挂进新的样本文件夹
#      data/20261225_train_runs_with_closed_loop/runs/；
#   2. 现在的训练集 data/20261221_train_runs_with_picked_forks 的运行也链接进去，collect、retake，核对原来的行逐个数相同、
#      考试用的四个起点一条都没有（same_earlier_rows.py）；
#   3. tools/retrain_unit.sh：模型 B 从 models/20261222_unit_tolerance 同一个种子的权重接着训，形状小网络和档次头从头重训，
#      训练设置（configs/unit.json 和它点到的三份配置）不变；新模型写在 models/20261225_unit_off_centre，默认模型不动；
#   4. 这台机器上 unit criteria 偶尔以“浮点异常”退出（退出码 136，README 第 53、54 节记过，原因没有查）：没写出 CRITERIA.json 就原样再算，最多三次；
#   5. retold：第 60 节确认考试的五组（data/20261223_closed_loop_exam）里执行过的动作，新模型、默认模型各重答一遍，写在
#      data/20261225_off_centre_checks/retold_<模型>_<组名>.json。
# 用法（在本工程根目录）：bash data/20261225_run_scripts/round12/train.sh
# 启动：setsid nohup bash data/20261225_run_scripts/round12/train.sh < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
LOOP=data/20261225_closed_loop_off_centre
OLD=data/20261221_train_runs_with_picked_forks
ALL=data/20261225_train_runs_with_closed_loop
MODEL=models/20261225_unit_off_centre
PREVIOUS=models/20261222_unit_tolerance
CHECKS=data/20261225_off_centre_checks
mkdir -p $ALL/logs $CHECKS
echo "TRAIN_START $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
md5sum configs/unit.json configs/model_field_unit.json configs/shape_net.json configs/level_head.json tools/retrain_unit.sh worldmodel/model/unit.py \
    worldmodel/model/data.py worldmodel/planner/closed_loop.py
[ -e $ALL/CLOSED_LOOP_RUNS.json ] || $PY -m worldmodel.planner.closed_loop as_forks $LOOP $ALL 123
echo "AS_FORKS exit $? $(date -u +%FT%TZ)"
[ -e $ALL/CLOSED_LOOP_RUNS.json ] || exit 1
for FOLDER in $OLD/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $ALL/runs/$(basename $FOLDER); done
echo "LINKED $OLD total $(ls $ALL/runs | wc -l)"
taskset -c 0-15 $PY -m worldmodel.datagen.generate collect $ALL > $ALL/logs/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
taskset -c 0-15 $PY -m worldmodel.datagen.generate retake $ALL 16 > $ALL/logs/retake.log 2>&1
echo "RETAKE exit $? $(date -u +%FT%TZ)"
$PY data/20261225_run_scripts/round12/same_earlier_rows.py $OLD $ALL 123
SAME=$?
echo "SAME_EARLIER_ROWS exit $SAME $(date -u +%FT%TZ)"
[ $SAME = 0 ] || exit 1
echo "RETRAIN_START $(date -u +%FT%TZ)"
PY=$TORCH bash tools/retrain_unit.sh $MODEL $ALL $PREVIOUS
echo "RETRAIN exit $? $(date -u +%FT%TZ)"
for TRY in 1 2 3; do
    [ -e $MODEL/CRITERIA.json ] && break
    $TORCH -B -m worldmodel.model.unit criteria configs/unit.json $MODEL > $MODEL/logs/criteria_again_$TRY.log 2>&1
    echo "CRITERIA again $TRY exit $? $(date -u +%FT%TZ)"
done
tail -n 30 $MODEL/DONE
for NAME in off_centre default; do
    DIR=$MODEL
    [ $NAME = default ] && DIR=$PREVIOUS
    echo "{\"model_dirs\": [\"$DIR/seed0/combined\", \"$DIR/seed1/combined\", \"$DIR/seed2/combined\"]}" > $CHECKS/model_dirs_$NAME.json
    for GROUP in back far across rounder move_reshape; do
        $TORCH -B -m worldmodel.planner.closed_loop retold $CHECKS/model_dirs_$NAME.json data/20261223_closed_loop_exam/$GROUP $CHECKS/retold_${NAME}_$GROUP.json
    done
    echo "RETOLD $NAME exit $? $(date -u +%FT%TZ)"
done
echo "TRAIN_DONE $(date -u +%FT%TZ)"
