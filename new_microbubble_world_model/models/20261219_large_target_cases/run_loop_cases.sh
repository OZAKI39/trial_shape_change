#!/bin/bash
# 2026-12-20：闭环的例子动画。把三条闭环任务的运行文件夹（data/20261219_closed_loop/tasks/<任务>/run，编号各不相同）链接成一小批
# data/20261219_closed_loop/cases/runs/（另把大团靶子的 98 个分叉也链接进来：一步检验的统计只有 3 条运行时算不出来），照常 collect、retake；最后用的模型种子 0 在它上面做一步检验（PREDICTIONS.npz 落在
# models/20261219_large_target_cases/closed_loop/field_no_plates_shape_levels_seed0/，里面是指向模型文件的链接）；再用
# figures/test_cases.py 按编号把三条运行整条画出来（压实的几步 + 闭环的每一步：画面、这一步挑的声阱、模型对这一步的预测）。
#   shape_130039_model_gain  长的起点变圆：模型挑了零线垂直于长轴的线形三对，一步就到
#   shape_130023_model_gain  圆的起点变长：线形三对压了 10 步没到目标
#   move_130047_model_gain   搬运：模型挑了对准点偏向目标的点形三对，团第一步就被甩出去、裂开
# 用法（在本工程根目录，笔记本上；$PYT、$SIM、PYTHONPATH 同 run_cases.sh）：bash models/20261219_large_target_cases/run_loop_cases.sh
DIR=models/20261219_large_target_cases
SEED=$DIR/closed_loop/field_no_plates_shape_levels_seed0
DATA=data/20261219_closed_loop/cases
mkdir -p $SEED $DATA/runs $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../../20261219_fork_trained/all_forks/field_no_plates_shape_levels_seed0/$NAME $SEED/$NAME
done
ln -sfn ../../tasks/shape_130039_model_gain/run $DATA/runs/run_130039
ln -sfn ../../tasks/shape_130023_model_gain/run $DATA/runs/run_130023
ln -sfn ../../tasks/move_130047_model_gain/run $DATA/runs/run_130047
for FOLDER in data/20261219_large_targets_both_tiers/runs/run_*; do ln -sfn ../../../20261219_large_targets_both_tiers/runs/$(basename $FOLDER) $DATA/runs/$(basename $FOLDER); done
$SIM -B -m worldmodel.datagen.generate collect $DATA > $DIR/logs/loop_collect.log 2>&1
$SIM -B -m worldmodel.datagen.generate retake $DATA 8 > $DIR/logs/loop_retake.log 2>&1
echo "dataset exit $?"
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/loop_seed0.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261219_closed_loop_cases 130039 130023 130047 > $DIR/logs/loop_cases.log 2>&1
echo "cases exit $?"
