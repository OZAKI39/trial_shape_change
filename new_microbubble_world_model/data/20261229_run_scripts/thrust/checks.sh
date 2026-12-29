#!/bin/bash
# README 第 70 节，只读样本的两样（用户 2026-12-29 “这一轮换一个做法”）：第二条线、估计办法的离线检验。都在 4 个考试起点的 860 条
# 检验分叉上（data/20261229_thrust_forks_exam；一条都不进训练），不跑仿真。
#   1. 检验分叉合成样本：collect、retake（对着最大的团的那一份）；
#   2. 第二条线（lines.py … all …）：斜率 10 格各不低于 0.8；位置预测落在重标后范围里的比例五个组合各不低于 80 %（不带 b）。
#      范围是 loops.sh lines 末尾给新模型重标的 models/20261229_unit_free_drift/ERROR_RANGE.json；默认模型在同一批样本上的也算一遍
#      （对照，用它自己的范围）；
#   3. 估计办法（planner/estimate.py offline）：用每条分叉的前 1、2、3、6 步估 wall_strength 和自由漂移，和真值比；只报、不设线。
# 用法（在本工程根目录）：bash data/20261229_run_scripts/thrust/checks.sh
# 启动：setsid nohup bash data/20261229_run_scripts/thrust/checks.sh < /dev/null >> 日志文件 2>&1 &
# 换一版模型跑同一套（README 第 71 节）：环境变量 MODEL = 模型的文件夹，LINES = 算线的脚本，RESULTS = 结果写到哪个文件夹
# （默认是第 70 节的：models/20261229_unit_free_drift、thrust/lines.py、data/20261229_thrust_forks）。
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
EXAM=data/20261229_thrust_forks_exam
NOTES=data/20261229_thrust_forks
MODEL=${MODEL:-models/20261229_unit_free_drift}
PREVIOUS=models/20261222_unit_tolerance
LINES=${LINES:-data/20261229_run_scripts/thrust/lines.py}
RESULTS=${RESULTS:-$NOTES}
mkdir -p $EXAM/logs $RESULTS
echo "CHECKS_START $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
md5sum $LINES worldmodel/planner/estimate.py configs/estimate.json $NOTES/combos/COMBOS.json $MODEL/ERROR_RANGE.json $PREVIOUS/ERROR_RANGE.json
echo "EXAM_FORKS $(ls $EXAM/runs/*/RUN.json | wc -l)"
[ -e $EXAM/dataset.npz ] || taskset -c 0-15 $PY -m worldmodel.datagen.generate collect $EXAM > $EXAM/logs/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
[ -e $EXAM/dataset_main_clump.npz ] || taskset -c 0-15 $PY -m worldmodel.datagen.generate retake $EXAM 16 > $EXAM/logs/retake.log 2>&1
echo "RETAKE exit $? $(date -u +%FT%TZ)"
$TORCH -B $LINES $MODEL $EXAM all $NOTES/combos/COMBOS.json $RESULTS/LINE_TWO.json $MODEL/ERROR_RANGE.json > $RESULTS/line_two.log 2>&1
echo "LINE_TWO exit $? $(date -u +%FT%TZ)"
$TORCH -B $LINES $PREVIOUS $EXAM all $NOTES/combos/COMBOS.json $RESULTS/LINE_TWO_default.json $PREVIOUS/ERROR_RANGE.json > $RESULTS/line_two_default.log 2>&1
echo "LINE_TWO_default exit $? $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.estimate offline configs/estimate.json $MODEL $EXAM $NOTES/combos/COMBOS.json $RESULTS/ESTIMATE_OFFLINE.json > $RESULTS/estimate_offline.log 2>&1
echo "ESTIMATE exit $? $(date -u +%FT%TZ)"
$TORCH -c "
import json
one = json.load(open('$RESULTS/LINE_TWO.json'))
print('slopes', json.dumps(one['slopes']), 'used', one['used'])
print('shares', json.dumps({slot: round(some['share'], 3) for slot, some in one['inside_range']['by_slot'].items()}))
print('LINE_TWO_PASSED' if one['slope_line_passed'] and one['share_line_passed'] else 'LINE_TWO_FAILED')"
echo "CHECKS_DONE $(date -u +%FT%TZ)"
