#!/bin/bash
# 笔记本上的回归（README 第 69 节）：第 65 节那条回归任务（configs/closed_loop_slope_regression.json 的 move_130055_model：平放、
# 芯片的 helmet、默认模型，没有 drift、free_drift）跑一遍，写在 data/20261228_vessel_programs/<NAME>/；给了 BASELINE 就和那一遍逐步比
# （small_tests/same_steps.py：每次决策挑的候选、状态、量到的变化、模型说的变化、每个候选的 p 和 D 全部逐位相同才算相同）。
# 笔记本和租的机器算出来的数逐位不同（README 第 55 节），所以笔记本上的回归只和笔记本上的基线比。
# 用法（在本工程根目录；SIM = 仿真器的解释器，PYTHONPATH 照 README 设好）：
#     bash data/20261228_run_scripts/vessel_programs/laptop_regression.sh SITE_JSON NAME [BASELINE]
SITE=$1
OUT=data/20261228_vessel_programs/$2
STATES=data/20261220_large_test_starts/FORK_STATES.json
mkdir -p $OUT
[ -e $OUT/config.json ] || cp configs/closed_loop_slope_regression.json $OUT/config.json
echo "START $2 $(date -u +%FT%TZ)"
$SIM -B -m worldmodel.planner.closed_loop tasks $OUT/config.json $STATES $OUT
$SIM -B -m worldmodel.planner.closed_loop batch $SITE $OUT/config.json $OUT 1 >> $OUT/batch.log 2>&1
echo "DONE $2 exit $? $(date -u +%FT%TZ)"
if [ -n "$3" ]; then
    $SIM -B data/20261228_run_scripts/small_tests/same_steps.py $OUT/tasks/move_130055_model data/20261228_vessel_programs/$3/tasks/move_130055_model \
        $OUT/SAME_STEPS.json
fi
