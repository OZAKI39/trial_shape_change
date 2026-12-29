#!/bin/bash
# 笔记本上试走（README 第 69 节）：一份连着走的配置里的几条短任务，写在 data/20261228_vessel_programs/<NAME>/；只看程序走不走得通、
# 记录全不全，不算成绩。CONFIG 不给 = configs/closed_loop_route_trial.json（芯片上，一个起点往前、往回各一条）；进血管的程序写完以后
# 在 W1 处试走用 configs/closed_loop_route_w1_trial.json（data/20261228_run_scripts/vessel_programs/make_w1_trial.py 写的）。
# 用法（在本工程根目录；SIM = 仿真器的解释器，PYTHONPATH 照 README 设好）：
#     bash data/20261228_run_scripts/legs_in_a_row/laptop_trial.sh SITE_JSON NAME [CONFIG]
SITE=$1
OUT=data/20261228_vessel_programs/$2
STATES=data/20261220_large_test_starts/FORK_STATES.json
mkdir -p $OUT
[ -e $OUT/config.json ] || cp ${3:-configs/closed_loop_route_trial.json} $OUT/config.json
echo "START $2 $(date -u +%FT%TZ)"
$SIM -B -m worldmodel.planner.closed_loop tasks $OUT/config.json $STATES $OUT
$SIM -B -m worldmodel.planner.closed_loop batch $SITE $OUT/config.json $OUT 2 >> $OUT/batch.log 2>&1
echo "DONE $2 exit $? $(date -u +%FT%TZ)"
$SIM -B -m worldmodel.planner.legs report $OUT/config.json $OUT $OUT/ROUTE_REPORT.json
