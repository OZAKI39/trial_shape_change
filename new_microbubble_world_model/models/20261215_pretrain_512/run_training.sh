#!/bin/bash
# 2026-12-15 正式一批预训练数据（data/20261215_pretrain_512，512 条运行 × 30 步）上的响应模型：
# 出练习题 → 训练一个模型 → 在测试运行上检验 → 按样本里存下的标记分组再报一遍。
# 模型的配置是 configs/model_mix_in.json 原样（随机数种子 0），只把练习题文件的路径换成这一批的（configs/mix_in_seed0.json）。
# 在笔记本上跑（服务器的环境里没有 PyTorch）。在工程根目录运行：bash models/20261215_pretrain_512/run_training.sh
SIM_PY=/home/lzy/projects/new_microbubble_aggregation/.venv/bin/python
TORCH_PY=/home/lzy/projects/new_microbubble_experiment/experiment/.venv_baseline312/bin/python
DATA=data/20261215_pretrain_512
PRACTICE=data/20261215_practice_pretrain_512
OUT=models/20261215_pretrain_512
CONFIG=$OUT/configs/mix_in_seed0.json
PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation:/home/lzy/projects/new_microbubble_experiment/experiment/microbubble_tracking \
  $SIM_PY -B -W error::RuntimeWarning -m worldmodel.datagen.practice $CONFIG $DATA $PRACTICE > $OUT/logs/practice.log 2>&1 \
&& PYTHONPATH=. $TORCH_PY -B -m worldmodel.model.train $CONFIG $DATA $OUT/mix_in_seed0 > $OUT/logs/mix_in_seed0.train.log 2>&1 \
&& PYTHONPATH=. $TORCH_PY -B -m worldmodel.model.check $OUT/mix_in_seed0 $DATA > $OUT/logs/mix_in_seed0.check.log 2>&1 \
&& PYTHONPATH=. $TORCH_PY -B -m worldmodel.model.check_by_tag $OUT/mix_in_seed0 $DATA > $OUT/logs/mix_in_seed0.check_by_tag.log 2>&1
echo "exit $? $(date)" > $OUT/logs/DONE
