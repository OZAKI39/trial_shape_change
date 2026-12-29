#!/bin/bash
# README 第 70 节，补数据第二步：带推力的分叉并进训练集，从默认模型接着训三个种子，算四条判据和第一条线（做法同第 62 节的 train.sh）。
#   1. 现在的训练集 data/20261221_train_runs_with_picked_forks（默认模型训练用的那一份）的运行、这一轮进训练的分叉
#      data/20261229_thrust_forks 的运行，都链接进新的样本文件夹 data/20261229_train_runs_with_thrust_forks/runs/；collect、retake；
#      核对原来的行逐个数相同、考试用的四个起点一条都没有（round12/same_earlier_rows.py，新加的候选号从 183 起）；
#   2. tools/retrain_unit.sh（UNIT=configs/unit_free_drift.json：模型多“自由漂移”这项输入，分法里多候选 183–655，别的设置不变）：
#      模型 B 从 models/20261222_unit_tolerance 同一个种子的权重接着训（多出来的 2 列权重从 0 开始），形状小网络和档次头从头重训；
#      新模型写在 models/20261229_unit_free_drift，默认模型不动；
#   3. 这台机器上 unit criteria 偶尔以“浮点异常”退出（README 第 53、54 节记过）：没写出 CRITERIA.json 就原样再算，最多三次
#      （还不行就在笔记本上算，同第 62 节）；
#   4. 第一条线（lines.py：进训练的大团新样本上，五种 × 减慢倍数两组的斜率）：写 data/20261229_thrust_forks/LINE_ONE.json；默认模型在
#      同一批样本上的也算一遍（LINE_ONE_default.json，对照用：它没有自由漂移这项输入）。
# 第一条线不过时到此为止（最后一行是 LINE_ONE_FAILED），后面的闭环不跑。
# 用法（在本工程根目录）：bash data/20261229_run_scripts/thrust/train.sh
# 启动：setsid nohup bash data/20261229_run_scripts/thrust/train.sh < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OLD=data/20261221_train_runs_with_picked_forks
FORKS=data/20261229_thrust_forks
ALL=data/20261229_train_runs_with_thrust_forks
MODEL=models/20261229_unit_free_drift
PREVIOUS=models/20261222_unit_tolerance
NOTES=data/20261229_thrust_forks
UNIT=configs/unit_free_drift.json
LINES=data/20261229_run_scripts/thrust/lines.py
mkdir -p $ALL/runs $ALL/logs
echo "TRAIN_START $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
md5sum $UNIT configs/model_field_unit_free_drift.json configs/shape_net.json configs/level_head.json tools/retrain_unit.sh worldmodel/model/unit.py \
    worldmodel/model/data.py worldmodel/model/net.py worldmodel/model/train.py worldmodel/datagen/generate.py $LINES $NOTES/combos/COMBOS.json
for FOLDER in $OLD/runs/run_* $FORKS/runs/run_*; do
    [ -e $FOLDER/RUN.json ] && ln -sfn $(readlink -f $FOLDER) $ALL/runs/$(basename $FOLDER)
done
echo "LINKED old $(ls $OLD/runs | wc -l) forks $(ls $FORKS/runs/*/RUN.json | wc -l) total $(ls $ALL/runs | wc -l)"
[ -e $ALL/dataset.npz ] || taskset -c 0-15 $PY -m worldmodel.datagen.generate collect $ALL > $ALL/logs/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
[ -e $ALL/dataset_main_clump.npz ] || taskset -c 0-15 $PY -m worldmodel.datagen.generate retake $ALL 16 > $ALL/logs/retake.log 2>&1
echo "RETAKE exit $? $(date -u +%FT%TZ)"
$PY data/20261225_run_scripts/round12/same_earlier_rows.py $OLD $ALL 183
SAME=$?
echo "SAME_EARLIER_ROWS exit $SAME $(date -u +%FT%TZ)"
[ $SAME = 0 ] || exit 1
echo "RETRAIN_START $(date -u +%FT%TZ)"
PY=$TORCH UNIT=$UNIT bash tools/retrain_unit.sh $MODEL $ALL $PREVIOUS
echo "RETRAIN exit $? $(date -u +%FT%TZ)"
for TRY in 1 2 3; do
    [ -e $MODEL/CRITERIA.json ] && break
    $TORCH -B -m worldmodel.model.unit criteria $UNIT $MODEL > $MODEL/logs/criteria_again_$TRY.log 2>&1
    echo "CRITERIA again $TRY exit $? $(date -u +%FT%TZ)"
done
tail -n 30 $MODEL/DONE
$TORCH -B $LINES $MODEL $ALL train $NOTES/combos/COMBOS.json $NOTES/LINE_ONE.json > $NOTES/line_one.log 2>&1
echo "LINE_ONE exit $? $(date -u +%FT%TZ)"
$TORCH -B $LINES $PREVIOUS $ALL train $NOTES/combos/COMBOS.json $NOTES/LINE_ONE_default.json > $NOTES/line_one_default.log 2>&1
echo "LINE_ONE_default exit $? $(date -u +%FT%TZ)"
$TORCH -c "
import json
one = json.load(open('$NOTES/LINE_ONE.json'))
print('slopes', json.dumps(one['slopes']), 'used', one['used'])
print('LINE_ONE_PASSED' if one['slope_line_passed'] else 'LINE_ONE_FAILED')"
echo "TRAIN_DONE $(date -u +%FT%TZ)"
