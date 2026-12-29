#!/bin/bash
# README 第 70 节的例子动画：新模型（models/20261229_unit_free_drift）种子 0 的组合模型在 4 个考试起点的带推力的分叉上（一条没进训练）。
# 做法同 data/20261221_run_scripts/round5/model_cases.sh：种子 0 在这批分叉的样本上做一步检验（PREDICTIONS.npz 落在
# MODEL/cases/seed0_combined/，里面是指向模型文件的链接），再画六条分叉（只放分叉以后的 6 步）。六条是跑之前按“五种动作各一条、
# 再加一条血管里的减慢倍数”定的，不看模型答得好不好；都是过团心的那一种，芯片斜 10°：
#   1816130055  全关                 起点 130055，沿通道斜，起点自己的 wall_strength
#   1824130063  一对的长条坑         起点 130063，同上
#   1864130071  三对的长条坑         起点 130071，同上
#   1856130079  一对的圆坑           起点 130079，同上
#   2240130055  三对的圆坑           起点 130055，横着斜
#   2896130063  三对的长条坑         起点 130063，沿通道斜，wall_strength 取这个团在血管里的减慢倍数对应的值
# 样本文件夹 data/20261229_thrust_forks_exam 要先在笔记本上合过（generate collect、retake）。
# 用法（在本工程根目录，笔记本上；$PYT、$SIM、PYTHONPATH 同画图的程序，$PYT、$SIM 要 export 给这个脚本）：
#   bash data/20261229_run_scripts/thrust/cases.sh
# 换一版模型画同样的六条（README 第 71 节）：环境变量 MODEL = 模型的文件夹，FIGURES = 动画放哪（默认是第 70 节的）。
MODEL=${MODEL:-models/20261229_unit_free_drift}
FIGURES=${FIGURES:-figures/20261229_thrust_cases}
DIR=$MODEL/cases
SEED=$DIR/seed0_combined
DATA=data/20261229_thrust_forks_exam
mkdir -p $SEED $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
    ln -sfn ../../seed0/combined/$NAME $SEED/$NAME
done
PYTHONPATH=. $PYT -B -m worldmodel.model.check $SEED $DATA > $DIR/logs/seed0.check.log 2>&1
echo "check exit $?"
$SIM -B -m worldmodel.figures.test_cases configs/site_laptop.json $DATA $SEED $FIGURES fork_steps \
    1816130055 1824130063 1864130071 1856130079 2240130055 2896130063 > $DIR/logs/cases.log 2>&1
echo "cases exit $?"
