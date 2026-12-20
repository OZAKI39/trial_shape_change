#!/bin/bash
# 2026-12-20：“找一种不带漩涡的办法搬动大团”这一轮的例子动画。把要画的运行链接成一小批 data/20261220_closed_loop/cases/runs/：
#   三条闭环任务的运行文件夹（data/20261220_closed_loop/tasks/<任务>/run，起点各不相同，所以编号也各不相同）
#     move_130023_model_gain  圆的起点，搬运：三个两步的搬运动作，6 步到位
#     move_130047_model_gain  长的起点，搬运：搬到位以后形状变圆了，再用线形三对拉回去，11 步到位
#     move_130031_model       圆的起点，搬运：12 步用完，离目标还差 48 微米
#   这一轮的 32 个分叉（data/20261220_transport_forks）；另把上一轮大团靶子的 98 个分叉也链接进来（一步检验的统计在运行太少时算不出来）。
# 照常 collect、retake；默认模型种子 0 在它上面做一步检验（PREDICTIONS.npz 落在 models/20261220_no_swirl_cases/
# field_no_plates_shape_levels_seed0/，里面是指向模型文件的链接）；再用 figures/test_cases.py 画：
#   fork_steps  同一个起点（130023）上的三个分叉，只放分叉以后的 6 步，团的两半涂成两种颜色：胜出的搬运做法 B40（候选 19）、
#               稳住不动的 B0（候选 20）、调弱的点形三对 P50（候选 21）。分叉的编号 = 起点的编号 + 8000000 ×（候选号 + 1）
#   按编号      三条闭环任务整条画出来（压实的几步 + 闭环的每一步）
# 用法（在本工程根目录，笔记本上；$PYT = 带 PyTorch 的解释器，$SIM = 仿真器环境的解释器，PYTHONPATH 同画图的程序）：
#   bash models/20261220_no_swirl_cases/run_cases.sh
DIR=models/20261220_no_swirl_cases
SEED=$DIR/field_no_plates_shape_levels_seed0
DATA=data/20261220_closed_loop/cases
mkdir -p $SEED $DATA/runs $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../20261219_fork_trained/all_forks/field_no_plates_shape_levels_seed0/$NAME $SEED/$NAME
done
ln -sfn ../../tasks/move_130023_model_gain/run $DATA/runs/run_130023
ln -sfn ../../tasks/move_130047_model_gain/run $DATA/runs/run_130047
ln -sfn ../../tasks/move_130031_model/run $DATA/runs/run_130031
for FOLDER in data/20261220_transport_forks/runs/run_*; do ln -sfn ../../../20261220_transport_forks/runs/$(basename $FOLDER) $DATA/runs/$(basename $FOLDER); done
for FOLDER in data/20261219_large_targets_both_tiers/runs/run_*; do ln -sfn ../../../20261219_large_targets_both_tiers/runs/$(basename $FOLDER) $DATA/runs/$(basename $FOLDER); done
$SIM -B -m worldmodel.datagen.generate collect $DATA > $DIR/logs/collect.log 2>&1
$SIM -B -m worldmodel.datagen.generate retake $DATA 8 > $DIR/logs/retake.log 2>&1
echo "dataset exit $?"
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/seed0.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261220_no_swirl_cases fork_steps 160130023 168130023 176130023 > $DIR/logs/fork_cases.log 2>&1
echo "fork cases exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261220_closed_loop_cases 130023 130047 130031 > $DIR/logs/loop_cases.log 2>&1
echo "loop cases exit $?"
