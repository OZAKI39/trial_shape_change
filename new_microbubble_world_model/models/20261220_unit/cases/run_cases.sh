#!/bin/bash
# 2026-12-21：README 第 52 节的例子动画（模型 = 整体重训的这一版 models/20261220_unit 的种子 0 的组合模型）。
# 样本用第 51 节例子动画的那一小批（data/20261220_closed_loop_all_candidates_new_actions/cases：4 个没见过的大团起点上的 72 个分叉、
# 第 49 节大团靶子的 98 个分叉、三条闭环任务；一步检验的统计在运行太少时算不出来，所以不另拆一批）。种子 0 在它上面做一步检验
# （PREDICTIONS.npz 落在 models/20261220_unit/cases/seed0_combined/，里面是指向模型文件的链接；这一版模型带“失败”出口，
# PREDICTIONS.npz 里有每条样本的把握，动画的 d 里多一条曲线），再画六个分叉（只放分叉以后的 6 步，团的两半涂成两种颜色）：
#   figures/20261220_unit_model_cases/       点形三对、真实里团被甩的三个：
#     起点 130055 候选 9（对准团心）、起点 130063 候选 10（对准点偏开）、起点 130071 候选 12（对准点偏开；三份模型平均把握最高的一个，0.46）
#   figures/20261220_unit_model_safe_cases/  线形和搬运、真实里没事的三个：
#     起点 130071 候选 5（线形三对）、起点 130063 候选 23（横着搬运；把握 0.27，过了控制器的界线 0.2）、起点 130079 候选 24（沿通道搬运）
# 动画里的把握是种子 0 一份模型的；判据 1-1 用的是三份的平均（models/20261220_unit/CRITERIA.npz）。
# 用法（在本工程根目录，笔记本上；$PYT、$SIM、PYTHONPATH 同画图的程序，$PYT、$SIM 要 export 给这个脚本）：bash models/20261220_unit/cases/run_cases.sh
DIR=models/20261220_unit/cases
SEED=$DIR/seed0_combined
DATA=data/20261220_closed_loop_all_candidates_new_actions/cases
mkdir -p $SEED $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../seed0/combined/$NAME $SEED/$NAME
done
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/seed0.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261220_unit_model_cases fork_steps 80130055 88130063 104130071 > $DIR/logs/point_trap_cases.log 2>&1
echo "point-trap cases exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED figures/20261220_unit_model_safe_cases fork_steps 48130071 192130063 200130079 > $DIR/logs/safe_cases.log 2>&1
echo "safe cases exit $?"
