#!/bin/bash
# 笔记本上的回归（README 第 70 节）：这一轮改过 planner/closed_loop.py（重答时可以给 wall_strength、b 只当读数、每个起点自己的改动）、
# datagen/simulate.py（朝任意方向斜）、model/net.py（自由漂移的刻度）以后，第 65 节那条回归任务（configs/closed_loop_slope_regression.json
# 的 move_130055_model：平放、芯片的 helmet、默认模型，没有 drift、free_drift）重跑一遍，和第 69 节在笔记本上留的基线
# （data/20261228_vessel_programs/laptop_baseline）逐步比（small_tests/same_steps.py：每次决策挑的候选、状态、量到的变化、模型说的
# 变化、每个候选的 p 和 D 全部逐位相同才算相同）。写在 data/20261229_thrust_forks/laptop_test/<NAME>/。
# 用法（在本工程根目录；SIM = 仿真器的解释器，PYTHONPATH 照 README 设好）：
#     bash data/20261229_run_scripts/thrust/laptop_regression.sh SITE_JSON NAME
SITE=$1
OUT=data/20261229_thrust_forks/laptop_test/$2
STATES=data/20261220_large_test_starts/FORK_STATES.json
mkdir -p $OUT
[ -e $OUT/config.json ] || cp configs/closed_loop_slope_regression.json $OUT/config.json
echo "START $2 $(date -u +%FT%TZ)"
$SIM -B -m worldmodel.planner.closed_loop tasks $OUT/config.json $STATES $OUT
$SIM -B -m worldmodel.planner.closed_loop batch $SITE $OUT/config.json $OUT 1 >> $OUT/batch.log 2>&1
echo "DONE $2 exit $? $(date -u +%FT%TZ)"
$SIM -B data/20261228_run_scripts/small_tests/same_steps.py $OUT/tasks/move_130055_model data/20261228_vessel_programs/laptop_baseline/tasks/move_130055_model \
    $OUT/SAME_STEPS.json
