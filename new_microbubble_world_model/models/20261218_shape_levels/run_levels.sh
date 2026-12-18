#!/bin/bash
# 改动 2、3、4：训练档次头（种子 K 的头接在种子 K 的组合模型上），新文件夹上带范围、不带范围各跑三项检验（check_holds 连同抽样连推），
# 最后把三个种子合起来（check_levels，带范围）。用法（在本工程根目录）：models/20261218_shape_levels/run_levels.sh CORES K ...
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
HERE=models/20261218_shape_levels
CORES=$1
shift
mkdir -p $HERE/logs
for K in "$@"; do
    NAME=field_no_plates_shape_levels_seed$K
    echo "$NAME start $(date -u +%FT%TZ) cores $CORES" >> $HERE/logs/DONE
    PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.level_head $HERE/configs/level_head_seed$K.json $DATA models/20261217_shape_net/field_no_plates_shape_net_seed$K $HERE/$NAME > $HERE/logs/$NAME.train.log 2>&1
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
echo "check_levels start $(date -u +%FT%TZ)" >> $HERE/logs/DONE
PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_levels $HERE $HERE/field_no_plates_shape_levels_seed0 $HERE/field_no_plates_shape_levels_seed1 \
    $HERE/field_no_plates_shape_levels_seed2 --largest-fraction-min 0.5 > $HERE/logs/check_levels_scope.log 2>&1
echo "check_levels exit $? $(date -u +%FT%TZ)" >> $HERE/logs/DONE
