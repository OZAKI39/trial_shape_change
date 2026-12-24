#!/bin/bash
# README 第 61 节的后一半：把“组内联立放到显卡上算”的开关放进闭环验一次——第 60 节确认考试的 36 条任务原样重跑，只多打开这个开关。
# 五组的配置还是 configs/closed_loop_exam_<组名>.json（一字不改）；模型、18 个候选、控制器、四个起点都不动。
# 开关写在站点设置里（worldmodel/datagen/simulate.py 开头的说明：从存档接着算的运行要这样写）：这里从 configs/site_server.json 抄一份、
# 加上 "group_solve": "gpu"，写成结果文件夹里的 site.json；configs/site_server.json 不改。
# 结果写在 data/20261224_closed_loop_exam_group_gpu/<组名>（新文件夹）；第 60 节的 data/20261223_closed_loop_exam 不动。
# 五组一组接一组地跑，一组里的任务同时做（它们共用一块显卡）。
# 用法（在本工程根目录）：bash data/20261224_run_scripts/gpu_small_test/closed_loop_exam_group_gpu.sh WORKERS      WORKERS = 同时做几条任务
# 启动：setsid nohup bash data/20261224_run_scripts/gpu_small_test/closed_loop_exam_group_gpu.sh 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
EXAM=data/20261224_closed_loop_exam_group_gpu
mkdir -p $EXAM
[ -e $EXAM/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$EXAM/site.json', 'w'), indent=1)"
md5sum worldmodel/planner/closed_loop.py worldmodel/datagen/generate.py worldmodel/datagen/simulate.py configs/closed_loop_exam_*.json configs/site_server.json \
    $EXAM/site.json /workspace/new_microbubble_aggregation/microbubble/bubble_response.py /workspace/new_microbubble_aggregation/microbubble/gpu.py \
    /workspace/new_microbubble_aggregation/microbubble/_warp_groups.py
echo "EXAM_START workers=$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
for GROUP in back far across rounder move_reshape; do
    OUT=$EXAM/$GROUP
    mkdir -p $OUT
    echo "GROUP_START $GROUP $(date -u +%FT%TZ)"
    [ -e $OUT/config.json ] || cp configs/closed_loop_exam_$GROUP.json $OUT/config.json
    $PY -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
    $PY -m worldmodel.planner.closed_loop batch $EXAM/site.json $OUT/config.json $OUT $1 >> $OUT/batch.log 2>&1
    echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
    $TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
    echo "COLLECT exit $? $(date -u +%FT%TZ)"
done
echo "EXAM_DONE $(date -u +%FT%TZ)"
