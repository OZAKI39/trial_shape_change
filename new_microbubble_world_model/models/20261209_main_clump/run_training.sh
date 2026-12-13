#!/bin/bash
# "主要的团 + 近邻"的模型：按 configs/model_main_clump.json 训练 3 次（只有随机数种子不同，每次 8 线程，三次同时跑），训练完各自在测试运行上检验。
# 在工程根目录运行：bash models/20261209_main_clump/run_training.sh
TORCH_PY=/home/lzy/projects/new_microbubble_experiment/experiment/.venv_baseline312/bin/python
DATA=data/20261208_group_16_clumps_2000
OUT=models/20261209_main_clump
for seed in 0 1 2; do
  (PYTHONPATH=. $TORCH_PY -B -m worldmodel.model.train $OUT/configs/main_clump_seed$seed.json $DATA $OUT/main_clump_seed$seed > $OUT/logs/main_clump_seed$seed.train.log 2>&1 \
   && PYTHONPATH=. $TORCH_PY -B -m worldmodel.model.check $OUT/main_clump_seed$seed $DATA > $OUT/logs/main_clump_seed$seed.check.log 2>&1) &
done
wait
date > $OUT/logs/DONE
