#!/bin/bash
# README 第 66 节的三个闭环试验（用户 2026-12-28 “对第 65 节的答复，和下一步”第四部分）：在租的机器上跑，加开始前的一条回归。
# 配置是 make_configs.py 写的 configs/closed_loop_drift_*.json；模型、候选、四个起点都不动，只跑 model，只多 drift 一节（漂移量 b）。
# 显卡开关照旧写在站点设置里：从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，写成结果文件夹里的 site.json。
# 结果写在 data/20261228_drift_tests/（新文件夹）：
#     regression/                      0° 的回归：第 65 节那条回归任务（configs/closed_loop_slope_regression.json，没有 drift 一节）用改过的程序
#                                      重跑，和第 61 节那一遍里的同一条逐步比（small_tests/same_steps.py；不同就停下，后面的都不跑）
#     slope_0deg/、slope_5deg/、slope_10deg/           试验一“只加坡，重做”的甲（b 初值 0，只靠反馈），各 12 条
#     slope_5deg_planned/、slope_10deg_planned/        试验一的乙（规划给 b 的初值，再加反馈），各 12 条
#     exam/<组名>/                     试验二“平放的考试”：第 60 节的 18 条任务，五组
#     rehearsal/ 或 rehearsal_planned/ 试验三“排练”：新阵列 + 按需要求解 + 斜 10° + 漂移量，12 条（试验一、二过线了才跑）
# 用法（在本工程根目录）：
#     bash data/20261228_run_scripts/drift_tests/run.sh tests WORKERS          回归、试验一、试验二；WORKERS = 试验一同时做几条任务
#     bash data/20261228_run_scripts/drift_tests/run.sh rehearsal NAME WORKERS  试验三；NAME = rehearsal（初值照甲）或 rehearsal_planned（照乙）
# 启动：setsid nohup bash data/20261228_run_scripts/drift_tests/run.sh tests 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261228_drift_tests
STATES=data/20261220_large_test_starts/FORK_STATES.json
mkdir -p $OUT
[ -e $OUT/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$OUT/site.json', 'w'), indent=1)"

one() {    # one 文件夹 配置名 同时几条：列任务、做完
    D=$OUT/$1
    mkdir -p $D
    [ -e $D/config.json ] || cp configs/closed_loop_$2.json $D/config.json
    $PY -m worldmodel.planner.closed_loop tasks $D/config.json $STATES $D
    $PY -m worldmodel.planner.closed_loop batch $OUT/site.json $D/config.json $D $3 >> $D/batch.log 2>&1
    echo "BATCH $1 exit $? finished $(ls $D/tasks/*/RESULT.json 2>/dev/null | wc -l) $(date -u +%FT%TZ)"
}

echo "STAGE_START $* $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
md5sum worldmodel/planner/closed_loop.py worldmodel/planner/fork_states.py worldmodel/planner/pits.py worldmodel/datagen/designed.py \
    configs/closed_loop_drift_*.json configs/closed_loop_slope_regression.json configs/site_server.json $OUT/site.json inputs/helmet_vessel_rig_two_rings.json
if [ "$1" = tests ]; then
    one regression slope_regression 1
    $PY data/20261228_run_scripts/small_tests/same_steps.py $OUT/regression/tasks/move_130055_model \
        data/20261224_closed_loop_exam_group_gpu/back/tasks/move_130055_model $OUT/regression/SAME_STEPS.json \
        || { echo "REGRESSION_DIFFERS $(date -u +%FT%TZ)"; exit 1; }
    echo "REGRESSION_SAME $(date -u +%FT%TZ)"
    ( for GROUP in back far across rounder move_reshape; do one exam/$GROUP drift_exam_$GROUP 4; done ) &    # 试验二和试验一同时跑，一组接一组
    for NAME in slope_0deg slope_5deg slope_5deg_planned slope_10deg slope_10deg_planned; do
        one $NAME drift_$NAME $2
    done
    wait
elif [ "$1" = rehearsal ]; then
    one $2 drift_$2 $3
fi
echo "STAGE_DONE $* $(date -u +%FT%TZ)"
