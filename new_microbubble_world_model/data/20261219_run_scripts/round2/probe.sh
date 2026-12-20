#!/bin/bash
# “改动清单（第二轮）”改动 2 的探路和造起点（用户 12-20 同意以后跑）：造 configs/large_targets.json 的 targets 里指定的几个大团靶子的起点
# （generate target：长团、分组、压实的几步，留下存档），同时造。造起点要解一个“泡对泡”的联立方程（一万个泡 3.5 GB，随泡数的平方涨），
# 单线程时 2 万个泡要一刻钟以上、再大按三次方涨，所以这里每个进程给 THREADS 个线程（只有线性代数库用得上；分叉照旧单线程）。
# 用法（在本工程根目录）：bash data/20261219_run_scripts/round2/probe.sh THREADS INDEX [INDEX ...]
# 启动：setsid nohup bash data/20261219_run_scripts/round2/probe.sh 8 0 1 < /dev/null >> /workspace/scratch/round2_20261219/probe.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=${OUT:-data/20261219_large_targets}     # 粗分组的对照造在另一个文件夹：OUT=data/20261219_large_targets_coarse_check bash …/probe.sh …
L=/workspace/scratch/round2_20261219
THREADS=$1
shift
mkdir -p $OUT $L
echo "PROBE_START threads $THREADS targets $* $(date -u +%FT%TZ)"
for I in "$@"; do
    (OPENBLAS_NUM_THREADS=$THREADS OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=1 PYTHONFAULTHANDLER=1 \
        $PY -m worldmodel.datagen.generate target configs/site_server.json configs/large_targets.json $OUT $I > $L/target_$(basename $OUT)_$I.log 2>&1
     echo "TARGET $I exit $? $(date -u +%FT%TZ)") &
done
wait
echo "PROBE_DONE $(date -u +%FT%TZ)"
