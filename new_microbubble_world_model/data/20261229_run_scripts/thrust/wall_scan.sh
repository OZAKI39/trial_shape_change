#!/bin/bash
# 离线扫描：默认模型认不认 wall_strength（通道壁修正的强弱）这个输入（2026-12-29，“这一轮换一个做法”的清单第三部分 2；README 第 70 节）。
# 不算仿真：两份现成的闭环记录里执行过的每个动作，把交给默认模型的 wall_strength 换成 0、0.1、…、1.5 这 16 个值各重答一遍
# （planner/closed_loop.py 的 retold，最后一个参数），再由 wall_scan.py 数每个取值下位置预测差的中位数。不带漂移量 b（retold 只问模型）。
#   flat   第 65 节平放的 12 条任务（data/20261228_small_tests/slope_0deg；薄片芯片，各团自己的 wall_strength）
#   w1     第 69 节管壁上那条 22 步的试走（data/20261228_vessel_programs/w1_trial；血管里减慢得少，交给模型的仍是团自己的 wall_strength）
# 用法（在本工程根目录）：TORCH=<带 PyTorch 的 python> bash data/20261229_run_scripts/thrust/wall_scan.sh
set -e
OUT=data/20261229_thrust_forks/wall_scan
for NAME_DIR in "flat data/20261228_small_tests/slope_0deg" "w1 data/20261228_vessel_programs/w1_trial"; do
    set -- $NAME_DIR
    for TENTHS in $(seq 0 15); do
        WALL=$(printf "%d.%d" $((TENTHS / 10)) $((TENTHS % 10)))
        $TORCH -B -m worldmodel.planner.closed_loop retold $2/config.json $2 $OUT/$1/retold_wall_$WALL.json "" $WALL
    done
done
$TORCH -B data/20261229_run_scripts/thrust/wall_scan.py $OUT data/20261229_thrust_forks/combos/STARTS.json
