#!/bin/bash
# 2026-12-18 之二的改动清单，改动 1：形状小网络多一个输入“声阱已开几步”（configs/shape_net_held.json）。
#   1. 核对旧的默认模型（第 45 节）一次连推逐位不变（same_old_rollout.py）；
#   2. 三个种子同时训（种子 K 配模型 B 种子 K，configs/shape_net_held_seed<K>.json），各自训完就在第 45 节合起来的数据上
#      跑一次整段检验（check_holds --largest-fraction-min 0.5，没有档次头，只连推一次）；
#   3. 和第 45 节的默认模型成对比较（compare_holds），写 COMPARE_HOLDS.json。
# 用法（在本工程根目录）：bash models/20261218_held_steps/run_held_steps.sh
# 日志在 models/20261218_held_steps/logs/，每一步开始、结束记在 logs/DONE。
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
CHECK=data/20261218_check_runs_with_512
HERE=models/20261218_held_steps
OLD=models/20261218_check_runs/field_no_plates_shape_levels_seed
KIND=field_no_plates_held_steps
CORES=(0-7 8-15 16-31)
mkdir -p $HERE/logs
mark() { echo "$1 $(date -u +%FT%TZ)" >> $HERE/logs/DONE; }
mark "same_old_rollout start"
PYTHONPATH=. taskset -c 0-15 $PY -B $HERE/same_old_rollout.py ${OLD}0 $CHECK > $HERE/logs/same_old_rollout.log 2>&1
mark "same_old_rollout exit $?"
for K in 0 1 2; do
    (
        mark "${KIND}_seed$K start cores ${CORES[$K]}"
        PYTHONPATH=. taskset -c ${CORES[$K]} $PY -B -m worldmodel.model.shape_net $HERE/configs/shape_net_held_seed$K.json $DATA \
            models/20261215_field/field_no_plates_seed$K $HERE/${KIND}_seed$K > $HERE/logs/${KIND}_seed$K.train.log 2>&1 \
        && PYTHONPATH=. taskset -c ${CORES[$K]} $PY -B -m worldmodel.model.check_holds $HERE/${KIND}_seed$K $CHECK --largest-fraction-min 0.5 \
            > $HERE/logs/${KIND}_seed$K.check_holds_scope.log 2>&1
        mark "${KIND}_seed$K exit $?"
    ) &
done
wait
mark "compare_holds start"
PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.compare_holds $HERE/COMPARE_HOLDS.json --old ${OLD}0 ${OLD}1 ${OLD}2 \
    --new $HERE/${KIND}_seed0 $HERE/${KIND}_seed1 $HERE/${KIND}_seed2 > $HERE/logs/compare_holds.log 2>&1
mark "compare_holds exit $?"
mark "BATCH_DONE"
