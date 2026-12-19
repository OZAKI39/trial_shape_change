#!/bin/bash
# 2026-12-19：分叉检验的例子动画（figures/test_cases.py 的 forks）要默认模型种子 0 在分叉的样本上的一步答案。
# 这个文件夹里的 field_no_plates_shape_levels_seed0/ 只放指向默认模型种子 0 的四个文件的链接（shape_net.pt、level_head.pt、BASE.json、
# TRAINING.json），一步检验（model.check，不带范围）写出来的 PREDICTIONS.npz、CHECK.json 等就落在这里，不动默认模型自己的文件夹。
# 用法（在本工程根目录）：bash models/20261219_fork_test/run_fork_cases.sh；日志在 models/20261219_fork_test/logs/。
PY=/workspace/envs/worldmodel_torch/bin/python
DIR=models/20261219_fork_test
SEED=$DIR/field_no_plates_shape_levels_seed0
mkdir -p $SEED $DIR/logs
for NAME in shape_net.pt level_head.pt BASE.json TRAINING.json; do
  ln -sfn ../../20261219_766_train_runs/field_no_plates_shape_levels_seed0/$NAME $SEED/$NAME
done
echo "fork check start $(date -u +%FT%TZ)" >> $DIR/logs/DONE
PYTHONPATH=. taskset -c 16-31 $PY -B -m worldmodel.model.check $SEED data/20261219_fork_test > $DIR/logs/fork_seed0.check.log 2>&1
echo "fork check exit $? $(date -u +%FT%TZ)" >> $DIR/logs/DONE
