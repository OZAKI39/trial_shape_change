#!/bin/bash
# README 第 68 节的两个闭环试验（用户 2026-12-28 “对第 67 节的答复，和下一步”第四部分）：在租的机器上跑，加开始前的两条回归。
# 配置是 make_configs.py 写的 configs/closed_loop_swirl_bound_*.json；模型、候选、四个起点都不动，只跑 model。
# 显卡开关照旧写在站点设置里：从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，写成结果文件夹里的 site.json。
# 结果写在 data/20261228_swirl_bound/（新文件夹）：
#     regression/          回归一：第 65 节那条回归任务（configs/closed_loop_slope_regression.json，没有 drift 一节，没有这一轮的两项）用改过的
#                          程序重跑，和第 61 节那一遍里的同一条逐步比（small_tests/same_steps.py；不同就停下，后面的都不跑）
#     regression_drift/    回归二：第 66 节甲的配置里 5° 稳住的一条任务重跑，和第 66 节的记录逐步比（不同也停下）
#     rehearsal/           试验一“排练，重跑”：新阵列 + 按需要求解（带 swirl_max）+ 斜 10° + 丁 + 漩涡检查只挡候选，12 条
#     exam/<组名>/          试验二“新阵列上平放的考试”：第 65.6 节的 18 条任务，五组；同样的组合，平放
#     plain_exam/<组名>/    试验二不过时才跑：不带 b、不带积分控制，其余同试验二
# 用法（在本工程根目录）：
#     bash data/20261228_run_scripts/swirl_bound/run.sh tests WORKERS     两条回归、试验一、试验二；WORKERS = 试验一同时做几条任务
#     bash data/20261228_run_scripts/swirl_bound/run.sh plain_exam        试验二不过时才跑的那一遍
# 启动：setsid nohup bash data/20261228_run_scripts/swirl_bound/run.sh tests 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261228_swirl_bound
STATES=data/20261220_large_test_starts/FORK_STATES.json
SAME=data/20261228_run_scripts/small_tests/same_steps.py
mkdir -p $OUT
[ -e $OUT/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$OUT/site.json', 'w'), indent=1)"

one() {    # one 文件夹 配置名 同时几条 [只做哪几条任务的清单]：列任务、做完
    D=$OUT/$1
    mkdir -p $D
    [ -e $D/config.json ] || cp configs/closed_loop_$2.json $D/config.json
    $PY -m worldmodel.planner.closed_loop tasks $D/config.json $STATES $D
    $PY -m worldmodel.planner.closed_loop batch $OUT/site.json $D/config.json $D $3 $4 >> $D/batch.log 2>&1
    echo "BATCH $1 exit $? finished $(ls $D/tasks/*/RESULT.json 2>/dev/null | wc -l) $(date -u +%FT%TZ)"
}

echo "STAGE_START $* $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
md5sum worldmodel/planner/closed_loop.py worldmodel/planner/fork_states.py worldmodel/planner/pits.py worldmodel/datagen/designed.py \
    configs/closed_loop_swirl_bound_*.json configs/closed_loop_drift_slope_5deg.json configs/closed_loop_slope_regression.json \
    configs/site_server.json $OUT/site.json inputs/helmet_vessel_rig_two_rings.json
if [ "$1" = tests ]; then
    one regression slope_regression 1
    $PY $SAME $OUT/regression/tasks/move_130055_model data/20261224_closed_loop_exam_group_gpu/back/tasks/move_130055_model \
        $OUT/regression/SAME_STEPS.json || { echo "REGRESSION_DIFFERS $(date -u +%FT%TZ)"; exit 1; }
    echo "REGRESSION_SAME $(date -u +%FT%TZ)"
    mkdir -p $OUT/regression_drift
    echo '["move_130055_00_model"]' > $OUT/regression_drift/ONLY.json
    one regression_drift drift_slope_5deg 1 $OUT/regression_drift/ONLY.json
    $PY $SAME $OUT/regression_drift/tasks/move_130055_00_model data/20261228_drift_tests/slope_5deg/tasks/move_130055_00_model \
        $OUT/regression_drift/SAME_STEPS.json || { echo "REGRESSION_DRIFT_DIFFERS $(date -u +%FT%TZ)"; exit 1; }
    echo "REGRESSION_DRIFT_SAME $(date -u +%FT%TZ)"
    ( for GROUP in back far across rounder move_reshape; do one exam/$GROUP swirl_bound_exam_$GROUP 4; done ) &    # 试验二和试验一同时跑，一组接一组
    one rehearsal swirl_bound_rehearsal $2
    wait
elif [ "$1" = plain_exam ]; then
    for GROUP in back far across rounder move_reshape; do one plain_exam/$GROUP swirl_bound_plain_exam_$GROUP 4; done
fi
echo "STAGE_DONE $* $(date -u +%FT%TZ)"
