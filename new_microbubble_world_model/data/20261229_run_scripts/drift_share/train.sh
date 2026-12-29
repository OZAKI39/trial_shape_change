#!/bin/bash
# README 第 71 节，训练这一步（用户 2026-12-29 “对第 70 节的答复”第二、三部分；做法同第 70 节的 thrust/train.sh，不造新数据）：
#   1. 开训前的两件核对（start_checks.py：平放的样本上新结构和默认模型逐位相同；全关的样本上位置差 = 起点的份额 × 自由漂移）。
#      笔记本上已经核过一遍，这里在这台机器上照样核，不过就不训；
#   2. tools/retrain_unit.sh（UNIT=configs/unit_drift_share.json：模型多“自由漂移直接加进位置的答案”这一项，接着训 24 遍，别的同第 70 节）：
#      模型 B 从默认模型 models/20261222_unit_tolerance 同一个种子的权重接着训（不从第 70 节的模型接），形状小网络和档次头从头重训；
#      样本还是 data/20261229_train_runs_with_thrust_forks 的 194,365 行；新模型写在 models/20261229_unit_drift_share，默认模型不动；
#   3. 这台机器上 unit criteria 偶尔以“浮点异常”退出：没写出 CRITERIA.json 就原样再算，最多三次（还不行就在笔记本上算）；
#   4. 第一条线（drift_share/lines.py，改过的算法）：写 data/20261229_drift_share/LINE_ONE.json。
# 第一条线不过时到此为止（最后一行是 LINE_ONE_FAILED）；过了也到此为止，后面各项先估机时再跑。
# 用法（在本工程根目录）：bash data/20261229_run_scripts/drift_share/train.sh
# 启动：setsid nohup bash data/20261229_run_scripts/drift_share/train.sh < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
TORCH=/workspace/envs/worldmodel_torch/bin/python
ALL=data/20261229_train_runs_with_thrust_forks
MODEL=models/20261229_unit_drift_share
PREVIOUS=models/20261222_unit_tolerance
NOTES=data/20261229_drift_share
UNIT=configs/unit_drift_share.json
SCRIPTS=data/20261229_run_scripts/drift_share
mkdir -p $NOTES
echo "TRAIN_START $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
md5sum $UNIT configs/model_field_unit_drift_share.json configs/shape_net.json configs/level_head.json tools/retrain_unit.sh worldmodel/model/unit.py \
    worldmodel/model/data.py worldmodel/model/net.py worldmodel/model/field.py worldmodel/model/train.py $SCRIPTS/start_checks.py $SCRIPTS/lines.py \
    data/20261229_thrust_forks/combos/COMBOS.json $ALL/dataset_main_clump.npz
$TORCH -B $SCRIPTS/start_checks.py configs/model_field_unit_drift_share.json $PREVIOUS $ALL $NOTES/START_CHECKS_machine.json > $NOTES/start_checks_machine.log 2>&1
echo "START_CHECKS exit $? $(date -u +%FT%TZ)"
$TORCH -c "
import json, sys
one = json.load(open('$NOTES/START_CHECKS_machine.json'))
fine = one['check_1_flat_bitwise_same'] and one['check_2_other_outputs_bitwise_same'] and one['check_2_all_off_largest_um'] < 0.001
print('START_CHECKS', 'PASSED' if fine else 'FAILED', one['check_2_all_off_largest_um'])
sys.exit(0 if fine else 1)" || exit 1
echo "RETRAIN_START $(date -u +%FT%TZ)"
PY=$TORCH UNIT=$UNIT bash tools/retrain_unit.sh $MODEL $ALL $PREVIOUS
echo "RETRAIN exit $? $(date -u +%FT%TZ)"
for TRY in 1 2 3; do
    [ -e $MODEL/CRITERIA.json ] && break
    $TORCH -B -m worldmodel.model.unit criteria $UNIT $MODEL > $MODEL/logs/criteria_again_$TRY.log 2>&1
    echo "CRITERIA again $TRY exit $? $(date -u +%FT%TZ)"
done
tail -n 30 $MODEL/DONE
$TORCH -B $SCRIPTS/lines.py $MODEL $ALL train data/20261229_thrust_forks/combos/COMBOS.json $NOTES/LINE_ONE.json > $NOTES/line_one.log 2>&1
echo "LINE_ONE exit $? $(date -u +%FT%TZ)"
$TORCH -c "
import json
one = json.load(open('$NOTES/LINE_ONE.json'))
print('slopes', json.dumps(one['slopes']), 'used', one['used'])
print('LINE_ONE_PASSED' if one['slope_line_passed'] else 'LINE_ONE_FAILED')"
echo "TRAIN_DONE $(date -u +%FT%TZ)"
