#!/bin/bash
# 2026-12-20：README 第 51 节的例子动画（模型 = 这一轮检验用的版本 new_actions 的种子 0）。把要画的运行链接成一小批
# data/20261220_closed_loop_all_candidates_new_actions/cases/runs/：
#   三条闭环任务的运行文件夹（全部候选都放开，新模型挑动作；起点各不相同）
#     shape_130055_model   圆的起点变长：线形三对，做成了
#     shape_130071_model   长的起点变圆
#     move_130063_model    搬运：第一步挑了对准点偏开的点形三对，团当场裂开
#   4 个检验用起点上的 72 个分叉（data/20261220_large_test_starts）；另把第 49 节大团靶子的 98 个分叉也链接进来（一步检验的统计在运行太少时算不出来）。
# 照常 collect、retake；new_actions 种子 0 在它上面做一步检验（PREDICTIONS.npz 落在 models/20261220_new_actions/cases/
# field_no_plates_shape_levels_seed0/，里面是指向模型文件的链接）；再画：
#   fork_steps  起点 130055 上的三个分叉（团的两半涂成两种颜色）：对准点偏开的点形三对（候选 11）、沿通道正方向搬运（24）、横着搬运（23）
#   按编号      三条闭环任务整条画出来
# 用法（在本工程根目录，笔记本上；$PYT、$SIM、PYTHONPATH 同画图的程序）：bash models/20261220_new_actions/cases/run_cases.sh
DIR=models/20261220_new_actions/cases
SEED=$DIR/field_no_plates_shape_levels_seed0
LOOP=data/20261220_closed_loop_all_candidates_new_actions
DATA=$LOOP/cases
mkdir -p $SEED $DATA/runs $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../new_actions/field_no_plates_shape_levels_seed0/$NAME $SEED/$NAME
done
ln -sfn ../../tasks/shape_130055_model/run $DATA/runs/run_130055
ln -sfn ../../tasks/shape_130071_model/run $DATA/runs/run_130071
ln -sfn ../../tasks/move_130063_model/run $DATA/runs/run_130063
for SOURCE in 20261220_large_test_starts 20261219_large_targets_both_tiers; do
    for FOLDER in data/$SOURCE/runs/run_*; do ln -sfn ../../../$SOURCE/runs/$(basename $FOLDER) $DATA/runs/$(basename $FOLDER); done
done
$SIM -B -m worldmodel.datagen.generate collect $DATA > $DIR/logs/collect.log 2>&1
$SIM -B -m worldmodel.datagen.generate retake $DATA 8 > $DIR/logs/retake.log 2>&1
echo "dataset exit $?"
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/seed0.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261220_new_actions_cases fork_steps 96130055 200130055 192130055 > $DIR/logs/fork_cases.log 2>&1
echo "fork cases exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261220_new_actions_loop_cases 130055 130071 130063 > $DIR/logs/loop_cases.log 2>&1
echo "loop cases exit $?"
