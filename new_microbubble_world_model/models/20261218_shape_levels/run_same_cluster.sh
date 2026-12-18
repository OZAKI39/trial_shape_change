#!/bin/bash
# 保持段改成按团的编号往下接（check_holds.holds）以后：给点名的模型带范围、不带范围各重跑一次整段检验（check_holds），
# 再把三个带档次头的种子合抽（check_levels，带范围），重存例子动画用的每一步的变化（hold_paths，带范围）。
# 重跑之前的文件在 logs/check_holds_before_same_cluster/（笔记本上）。
# 用法（在本工程根目录）：models/20261218_shape_levels/run_same_cluster.sh CORES MODEL_DIR ...
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
HERE=models/20261218_shape_levels
LOGS=$HERE/logs/same_cluster
CORES=$1
shift
mkdir -p $LOGS
for DIR in "$@"; do
    NAME=$(basename "$(dirname "$DIR")")_$(basename "$DIR")
    for SCOPE in "--largest-fraction-min 0.5" ""; do
        TAG=${SCOPE:+_scope}
        echo "$NAME$TAG start $(date -u +%FT%TZ) cores $CORES" >> $LOGS/DONE
        PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_holds "$DIR" $DATA $SCOPE > $LOGS/$NAME.check_holds$TAG.log 2>&1
        echo "$NAME$TAG exit $? $(date -u +%FT%TZ)" >> $LOGS/DONE
    done
done
LEVELS="$HERE/field_no_plates_shape_levels_seed0 $HERE/field_no_plates_shape_levels_seed1 $HERE/field_no_plates_shape_levels_seed2"
echo "check_levels start $(date -u +%FT%TZ)" >> $LOGS/DONE
PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_levels $HERE $LEVELS --largest-fraction-min 0.5 > $LOGS/check_levels_scope.log 2>&1
echo "check_levels exit $? $(date -u +%FT%TZ)" >> $LOGS/DONE
echo "hold_paths start $(date -u +%FT%TZ)" >> $LOGS/DONE
PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.hold_paths $HERE/HOLD_PATHS_SCOPE.npz $DATA $LEVELS --largest-fraction-min 0.5 > $LOGS/hold_paths_scope.log 2>&1
echo "hold_paths exit $? $(date -u +%FT%TZ)" >> $LOGS/DONE
