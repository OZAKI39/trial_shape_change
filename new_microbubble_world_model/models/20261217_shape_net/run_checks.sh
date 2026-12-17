#!/bin/bash
# 2026-12-17 “模型 B + 形状小网络”这一轮：给已有的模型带范围重跑三项检验（--largest-fraction-min 0.5：从“已经分散”的状态开始的
# 测试样本不用），结果写到 CHECK_SCOPE.json 等 *_SCOPE 文件，不覆盖原来的；不重训。
# 用法（在工程根目录）：bash models/20261217_shape_net/run_checks.sh 用哪几个核 模型文件夹 [模型文件夹 …]
# 同一次调用里的几个模型一个接一个；要同时跑就分几次调用，各用各的核（8 个快核是 0-15 号，16 个慢核是 16-31 号）。
# 日志在 models/20261217_shape_net/logs/（上一层文件夹名_模型文件夹名.检验名.log），每个模型开始、结束记在 logs/DONE。
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
LOGS=models/20261217_shape_net/logs
MIN=0.5
CORES=$1
shift
for DIR in "$@"; do
    NAME=$(basename "$(dirname "$DIR")")_$(basename "$DIR")
    echo "$NAME start $(date -u +%FT%TZ) cores $CORES" >> $LOGS/DONE
    PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check "$DIR" $DATA --largest-fraction-min $MIN > $LOGS/$NAME.check.log 2>&1 \
    && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_by_tag "$DIR" $DATA --largest-fraction-min $MIN > $LOGS/$NAME.check_by_tag.log 2>&1 \
    && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_holds "$DIR" $DATA --largest-fraction-min $MIN > $LOGS/$NAME.check_holds.log 2>&1
    echo "$NAME exit $? $(date -u +%FT%TZ)" >> $LOGS/DONE
done
