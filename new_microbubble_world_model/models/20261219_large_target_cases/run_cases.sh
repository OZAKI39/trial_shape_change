#!/bin/bash
# 2026-12-20：大团靶子的例子动画（figures/test_cases.py 的 forks，指定几个分叉）要最后用的模型种子 0 在大团靶子的样本上的一步答案。
# 这个文件夹里的 field_no_plates_shape_levels_seed0/ 只放指向 models/20261219_fork_trained/all_forks 种子 0 的四个文件的链接
# （shape_net.pt、level_head.pt、BASE.json、TRAINING.json），一步检验（model.check，不带范围）写出来的 PREDICTIONS.npz、CHECK.json 等落在这里。
# 用法（在本工程根目录，笔记本上；$PYT = 带 PyTorch 的解释器，$SIM = 仿真器环境的解释器，PYTHONPATH 同画图的程序）：
#   bash models/20261219_large_target_cases/run_cases.sh
DIR=models/20261219_large_target_cases
SEED=$DIR/field_no_plates_shape_levels_seed0
DATA=data/20261219_large_targets_both_tiers
mkdir -p $SEED $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../20261219_fork_trained/all_forks/field_no_plates_shape_levels_seed0/$NAME $SEED/$NAME
done
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/seed0.check.log 2>&1
echo "check exit $?"
# 每档两个：模型挑中的一个声阱（起点:候选 = 2:2 变圆，5:5 变长），和三对点形把团甩出去的一个（0:9、4:9）
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261219_large_target_cases \
    forks figures/20261219_large_targets/targets_all_starts_all_forks 2:2 0:9 5:5 4:9 > $DIR/logs/cases.log 2>&1
echo "cases exit $?"
