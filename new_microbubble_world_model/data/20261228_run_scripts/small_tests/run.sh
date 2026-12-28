#!/bin/bash
# README 第 65 节的两个小试验（用户 2026-12-28 定）：在租的机器上跑 72 条闭环任务，加开始前的一条回归。
# 配置是 make_configs.py 写的 configs/closed_loop_slope_*.json、configs/closed_loop_array_*.json；模型、候选、控制器、四个起点都不动，
# 只跑 model。显卡开关照旧写在站点设置里：从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，写成结果文件夹里的 site.json。
# 结果写在 data/20261228_small_tests/（新文件夹）：
#     slope_regression/                0° 的回归：确认考试“往回搬”一组的一条任务加 tilt_deg = 0 重跑，和第 61 节那一遍里的同一条逐步比
#                                      （same_steps.py；不同就停下，后面的都不跑）
#     slope_0deg/、slope_5deg/、slope_10deg/     小试验一“只加坡”，各 12 条，一个坡度接一个坡度地跑
#     array_copied_below/<组名>/、array_solved/<组名>/   小试验二“只换阵列”，两种开法各 18 条；两种开法同时跑，各自一组接一组
# 用法（在本工程根目录）：bash data/20261228_run_scripts/small_tests/run.sh WORKERS      WORKERS = 小试验一同时做几条任务
# 启动：setsid nohup bash data/20261228_run_scripts/small_tests/run.sh 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261228_small_tests
STATES=data/20261220_large_test_starts/FORK_STATES.json
HERE=data/20261228_run_scripts/small_tests
mkdir -p $OUT
[ -e $OUT/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$OUT/site.json', 'w'), indent=1)"
md5sum worldmodel/planner/closed_loop.py worldmodel/planner/fork_states.py worldmodel/planner/pairs.py worldmodel/planner/pits.py \
    worldmodel/datagen/designed.py worldmodel/datagen/simulate.py worldmodel/datagen/generate.py worldmodel/model/shape_net.py \
    configs/closed_loop_slope_*.json configs/closed_loop_array_*.json configs/site_server.json $OUT/site.json inputs/helmet_vessel_rig_two_rings.json \
    /workspace/new_microbubble_aggregation/microbubble/forces.py /workspace/new_microbubble_aggregation/microbubble/integration.py

one() {    # one 文件夹 配置名 同时几条：列任务、做完、汇总
    D=$OUT/$1
    mkdir -p $D
    [ -e $D/config.json ] || cp configs/closed_loop_$2.json $D/config.json
    $PY -m worldmodel.planner.closed_loop tasks $D/config.json $STATES $D
    $PY -m worldmodel.planner.closed_loop batch $OUT/site.json $D/config.json $D $3 >> $D/batch.log 2>&1
    echo "BATCH $1 exit $? finished $(ls $D/tasks/*/RESULT.json 2>/dev/null | wc -l) $(date -u +%FT%TZ)"
    $TORCH -B -m worldmodel.planner.closed_loop collect $D/config.json $D > $D/collect.log 2>&1
    echo "COLLECT $1 exit $? $(date -u +%FT%TZ)"
}

echo "TESTS_START workers=$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
one slope_regression slope_regression 1
$PY $HERE/same_steps.py $OUT/slope_regression/tasks/move_130055_model data/20261224_closed_loop_exam_group_gpu/back/tasks/move_130055_model \
    $OUT/slope_regression/SAME_STEPS.json || { echo "REGRESSION_DIFFERS $(date -u +%FT%TZ)"; exit 1; }
echo "REGRESSION_SAME $(date -u +%FT%TZ)"
for TILT in 0 5 10; do
    one slope_${TILT}deg slope_${TILT}deg $1
done
for SETTING in copied_below solved; do
    ( for GROUP in back far across rounder move_reshape; do one array_$SETTING/$GROUP array_${SETTING}_$GROUP 4; done ) &
done
wait
echo "TESTS_DONE $(date -u +%FT%TZ)"
