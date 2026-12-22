#!/bin/bash
# README 第 53 节的例子动画：一版整体模型（UNIT_DIR，tools/retrain_unit.sh 的结果）的种子 0 的组合模型在 4 个没见过的大团起点的分叉上。
# 样本和挑的六个分叉同第 52 节的例子动画（models/20261220_unit/cases/run_cases.sh），所以两节的动画能一个对一个地比：
# 样本 = data/20261220_closed_loop_all_candidates_new_actions/cases；种子 0 在它上面做一步检验
# （PREDICTIONS.npz 落在 UNIT_DIR/cases/seed0_combined/，里面是指向模型文件的链接），再画六个分叉（只放分叉以后的 6 步）：
#   figures/FIGURE_NAME_cases/       点形三对、真实里团被甩的三个：
#     起点 130055 候选 9（对准团心）、起点 130063 候选 10（对准点偏开）、起点 130071 候选 12（对准点偏开）
#   figures/FIGURE_NAME_safe_cases/  线形和搬运、真实里没事的三个：
#     起点 130071 候选 5（线形三对）、起点 130063 候选 23（横着搬运）、起点 130079 候选 24（沿通道搬运）
# 动画里的把握是种子 0 一份模型的；判据 1-1 用的是三份的平均（UNIT_DIR/CRITERIA.npz）。
# 用法（在本工程根目录，笔记本上；$PYT、$SIM、PYTHONPATH 同画图的程序，$PYT、$SIM 要 export 给这个脚本）：
#   bash data/20261221_run_scripts/round5/model_cases.sh UNIT_DIR FIGURE_NAME
DIR=$1/cases
SEED=$DIR/seed0_combined
DATA=data/20261220_closed_loop_all_candidates_new_actions/cases
mkdir -p $SEED $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../seed0/combined/$NAME $SEED/$NAME
done
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/seed0.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/$2_cases fork_steps 80130055 88130063 104130071 > $DIR/logs/point_trap_cases.log 2>&1
echo "point-trap cases exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/$2_safe_cases fork_steps 48130071 192130063 200130079 > $DIR/logs/safe_cases.log 2>&1
echo "safe cases exit $?"
