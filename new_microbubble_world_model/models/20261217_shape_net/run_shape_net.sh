#!/bin/bash
# 2026-12-17 “模型 B + 形状小网络”：训练形状小网络（种子 k 配模型 B 种子 k，configs/shape_net_seed<k>.json），
# 它的文件夹就是组合模型 field_no_plates_shape_net_seed<k>；然后给组合模型跑三项检验，带范围的（*_SCOPE，判据和图用）
# 和不带范围的（核对清单里 54 个保持段的自检数、画例子动画用）。
# 用法（在工程根目录）：bash models/20261217_shape_net/run_shape_net.sh 用哪几个核 种子 [种子 …]
# 日志在 models/20261217_shape_net/logs/，每个种子开始、结束记在 logs/DONE。
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
HERE=models/20261217_shape_net
CORES=$1
shift
for K in "$@"; do
    NAME=field_no_plates_shape_net_seed$K
    echo "$NAME start $(date -u +%FT%TZ) cores $CORES" >> $HERE/logs/DONE
    PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.shape_net $HERE/configs/shape_net_seed$K.json $DATA models/20261215_field/field_no_plates_seed$K $HERE/$NAME > $HERE/logs/$NAME.train.log 2>&1
    STATUS=$?
    for SCOPE in "--largest-fraction-min 0.5" ""; do
        [ $STATUS -eq 0 ] || break
        TAG=${SCOPE:+_scope}
        PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check $HERE/$NAME $DATA $SCOPE > $HERE/logs/$NAME.check$TAG.log 2>&1 \
        && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_by_tag $HERE/$NAME $DATA $SCOPE > $HERE/logs/$NAME.check_by_tag$TAG.log 2>&1 \
        && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_holds $HERE/$NAME $DATA $SCOPE > $HERE/logs/$NAME.check_holds$TAG.log 2>&1
        STATUS=$?
    done
    echo "$NAME exit $STATUS $(date -u +%FT%TZ)" >> $HERE/logs/DONE
done
