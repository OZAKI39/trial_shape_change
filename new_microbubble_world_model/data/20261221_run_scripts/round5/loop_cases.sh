#!/bin/bash
# README 第 53 节的闭环例子动画：一版整体模型（UNIT_DIR）的种子 0 的组合模型，画 LOOP_DIR 里的几条闭环任务
# （整条运行：压实的几步 + 闭环的每一步）。做法同第 51 节（models/20261220_new_actions/cases/run_cases.sh）：
# 把要画的任务的运行文件夹链接成一小批 LOOP_DIR/cases/runs/run_<起点的种子>，另把 4 个检验起点的 72 个分叉
# （data/20261220_large_test_starts）和第 49 节大团靶子的 98 个分叉（data/20261219_large_targets_both_tiers）也链接进来
# （一步检验的统计在运行太少时算不出来），collect、retake；种子 0 在它上面做一步检验（PREDICTIONS.npz 落在
# UNIT_DIR/cases/<LOOP_DIR 的名字>_seed0_combined/，里面是指向模型文件的链接），再按编号画到 figures/FIGURE_NAME/。
# 一个起点只能画一条任务（运行的编号 = 起点的种子）。动画里的把握是种子 0 一份模型的；控制器用的是三份的平均。
# LOOP_DIR 可以是 data/ 下面一层的文件夹，也可以再深一层（比如 data/20261225_closed_loop_off_centre_model/far）；
# FIGURE_NAME 可以带一层子文件夹（同一个起点在几组题里各画一条时，一组一个子文件夹，文件名才不会撞）。
# 用法（在本工程根目录，笔记本上；$PYT、$SIM、PYTHONPATH 同画图的程序，$PYT、$SIM 要 export 给这个脚本）：
#   bash data/20261221_run_scripts/round5/loop_cases.sh UNIT_DIR LOOP_DIR FIGURE_NAME TASK [TASK …]
#   TASK = LOOP_DIR/tasks 里的任务名，比如 move_130055_model
UNIT=$1
LOOP=$2
FIGURES=figures/$3
shift 3
DATA=$LOOP/cases
SEED=$UNIT/cases/$(basename $LOOP)_seed0_combined
mkdir -p $SEED $DATA/runs $UNIT/cases/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../seed0/combined/$NAME $SEED/$NAME
done
NUMBERS=""
for TASK in "$@"; do
    START=$(echo $TASK | cut -d_ -f2)
    ln -sfn ../../tasks/$TASK/run $DATA/runs/run_$START
    NUMBERS="$NUMBERS $START"
done
for SOURCE in 20261220_large_test_starts 20261219_large_targets_both_tiers; do
    for FOLDER in data/$SOURCE/runs/run_*; do ln -sfn $(realpath -s --relative-to=$DATA/runs $FOLDER) $DATA/runs/$(basename $FOLDER); done
done
LOGS=$UNIT/cases/logs/$(basename $LOOP)
$SIM -B -m worldmodel.datagen.generate collect $DATA > $LOGS.collect.log 2>&1
$SIM -B -m worldmodel.datagen.generate retake $DATA 8 > $LOGS.retake.log 2>&1
echo "dataset exit $?"
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $LOGS.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED $FIGURES $NUMBERS > $LOGS.loop_cases.log 2>&1
echo "loop cases exit $?"
