#!/bin/bash
# 改动 3 的第 1 项：给已有的模型带范围重跑整段检验（check_holds，多了按档次的指标；原有的数应当逐位不变）。
# 用法（在本工程根目录）：models/20261218_shape_levels/run_holds.sh CORES MODEL_DIR ...
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
LOGS=models/20261218_shape_levels/logs
CORES=$1
shift
mkdir -p $LOGS
for DIR in "$@"; do
    NAME=$(basename "$(dirname "$DIR")")_$(basename "$DIR")
    echo "$NAME start $(date -u +%FT%TZ) cores $CORES" >> $LOGS/DONE
    PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_holds "$DIR" $DATA --largest-fraction-min 0.5 > $LOGS/$NAME.check_holds_scope.log 2>&1
    echo "$NAME exit $? $(date -u +%FT%TZ)" >> $LOGS/DONE
done
