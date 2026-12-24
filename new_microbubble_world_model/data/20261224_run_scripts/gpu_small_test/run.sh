#!/bin/bash
# README 第 61 节的小测试（“量一量把仿真器的计算搬到显卡上值不值得”）在租的机器上跑的全部，一段接一段：
#   1  单独一份：大团上一个小步各部分用多久（原样、关掉 coupling_reuse、组内联立放到显卡上，三种设置；time_substeps.py）
#   2  同时 12 份（和正式采数据时一样多），原样
#   3  同时 12 份，组内联立放到显卡上（12 个进程共用一块显卡）
#   4  单独一份：组内联立这一块，处理器版对显卡版，四档泡数（time_group_solve.py）
#   5  同时 12 份：同上，12 份走同一张时间表
# 每个进程只用一个线程（同闭环）。结果写在 data/20261224_gpu_small_test/（新文件夹），不动已有的数据。
# 用法（在本工程根目录）：bash data/20261224_run_scripts/gpu_small_test/run.sh
# 启动：setsid nohup bash data/20261224_run_scripts/gpu_small_test/run.sh < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DIR=data/20261224_run_scripts/gpu_small_test
OUT=data/20261224_gpu_small_test
SITE=configs/site_server.json
COPIES=12
mkdir -p $OUT/logs
md5sum $DIR/time_substeps.py $DIR/time_group_solve.py configs/substep_timing.json configs/group_solve_timing.json worldmodel/datagen/simulate.py \
    /workspace/new_microbubble_aggregation/microbubble/bubble_response.py /workspace/new_microbubble_aggregation/microbubble/gpu.py \
    /workspace/new_microbubble_aggregation/microbubble/_warp_groups.py
echo "TEST_START $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader

$PY $DIR/time_substeps.py $SITE configs/substep_timing.json $OUT/substeps single single > $OUT/logs/substeps_single.log 2>&1
echo "1 SUBSTEPS_SINGLE exit $? $(date -u +%FT%TZ)"

for SET in together together_gpu; do
    for K in $(seq -w 1 $COPIES); do
        $PY $DIR/time_substeps.py $SITE configs/substep_timing.json $OUT/substeps $SET ${SET}_$K > $OUT/logs/substeps_${SET}_$K.log 2>&1 &
    done
    wait
    echo "SUBSTEPS_$SET finished $(ls $OUT/substeps/${SET}_??.json | wc -l) of $COPIES $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
done

$PY $DIR/time_group_solve.py $SITE configs/group_solve_timing.json $OUT/group_solve single 0 > $OUT/logs/group_solve_single.log 2>&1
echo "4 GROUP_SOLVE_SINGLE exit $? $(date -u +%FT%TZ)"

START=$(( $(date +%s) + 120 ))
for K in $(seq -w 1 $COPIES); do
    $PY $DIR/time_group_solve.py $SITE configs/group_solve_timing.json $OUT/group_solve together_$K $START > $OUT/logs/group_solve_together_$K.log 2>&1 &
done
sleep 150
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
wait
echo "5 GROUP_SOLVE_TOGETHER finished $(ls $OUT/group_solve/together_??.json | wc -l) of $COPIES $(date -u +%FT%TZ)"
echo "TEST_DONE $(date -u +%FT%TZ)"
