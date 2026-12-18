#!/bin/bash
# 2026-12-18 之二的改动清单，改动 3：数据量—准确率曲线。改动 1 没有采用，所以用现在 15 个输入的小网络（第 43 节的配置
# models/20261217_shape_net/configs/shape_net_seed<K>.json，种子 K 配模型 B 种子 K）：
#   1. 25 %、50 % 的训练运行（--train-runs-fraction）各训三个种子；100 % 按原样再训一遍（--train-runs-fraction 1），
#      和第 43 节的三个小网络逐个参数比（same_as_section43.log），相同才说明 100 % 那一点就是现有的三个；
#   2. 每个模型在第 45 节合起来的数据上跑一次整段检验（check_holds --largest-fraction-min 0.5，一次连推）；
#   3. 成对比较 50 % → 100 %、25 % → 100 %（compare_holds；--old 是少的那份，--new 是 100 %，差 = 100 % − 少的）。
# 三个种子同时跑，各用一组核。用法（在本工程根目录）：bash models/20261218_held_steps/run_learning_curve.sh
# 日志在 models/20261218_held_steps/learning_curve/logs/，每一步开始、结束记在 logs/DONE。
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
CHECK=data/20261218_check_runs_with_512
HERE=models/20261218_held_steps/learning_curve
KIND=field_no_plates_shape_net
CORES=(0-7 8-15 16-31)
mkdir -p $HERE/logs
mark() { echo "$1 $(date -u +%FT%TZ)" >> $HERE/logs/DONE; }
for K in 0 1 2; do
    (
        for PAIR in 25:0.25 50:0.5 100:1; do
            PART=${PAIR%%:*}
            NAME=${KIND}_runs${PART}_seed$K
            mark "$NAME start cores ${CORES[$K]}"
            PYTHONPATH=. taskset -c ${CORES[$K]} $PY -B -m worldmodel.model.shape_net models/20261217_shape_net/configs/shape_net_seed$K.json $DATA \
                models/20261215_field/field_no_plates_seed$K $HERE/$NAME --train-runs-fraction ${PAIR#*:} > $HERE/logs/$NAME.train.log 2>&1 \
            && PYTHONPATH=. taskset -c ${CORES[$K]} $PY -B -m worldmodel.model.check_holds $HERE/$NAME $CHECK --largest-fraction-min 0.5 \
                > $HERE/logs/$NAME.check_holds_scope.log 2>&1
            mark "$NAME exit $?"
        done
    ) &
done
wait
PYTHONPATH=. $PY -B - > $HERE/logs/same_as_section43.log 2>&1 <<EOF
import torch
for k in range(3):
    old = torch.load(f"models/20261217_shape_net/field_no_plates_shape_net_seed{k}/shape_net.pt", weights_only=True)["state"]
    new = torch.load(f"$HERE/${KIND}_runs100_seed{k}/shape_net.pt", weights_only=True)["state"]
    print("seed", k, "bit-identical" if old.keys() == new.keys() and all(torch.equal(old[n], new[n]) for n in old) else "DIFFERENT")
EOF
mark "same_as_section43 exit $?"
for PART in 50 25; do
    PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.compare_holds $HERE/COMPARE_HOLDS_runs${PART}_to_100.json \
        --old $HERE/${KIND}_runs${PART}_seed0 $HERE/${KIND}_runs${PART}_seed1 $HERE/${KIND}_runs${PART}_seed2 \
        --new $HERE/${KIND}_runs100_seed0 $HERE/${KIND}_runs100_seed1 $HERE/${KIND}_runs100_seed2 > $HERE/logs/compare_holds_runs${PART}_to_100.log 2>&1
    mark "compare_holds runs$PART to 100 exit $?"
done
mark "BATCH_DONE"
