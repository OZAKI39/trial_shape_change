#!/bin/bash
# README 第 70 节在租的机器上跑的闭环（用户 2026-12-29 “这一轮换一个做法”第四部分的第三、四条线，第五部分“连着走”）。
# 配置是 make_configs.py 写的；只跑 model 这一种控制器。显卡开关照旧写在站点设置里（configs/site_server.json 抄一份加 "group_solve": "gpu"）。
# 结果写在 data/20261229_thrust_loops/（新文件夹；文件夹的摆法同第 67 节，所以数由 data/20261228_run_scripts/integral_hold/report.py 原样来数）：
#     regression/                回归一：第 65 节那条回归任务（configs/closed_loop_slope_regression.json）用这一轮合到一起的程序重跑，和第 61 节
#                                那一遍里的同一条逐步比（small_tests/same_steps.py；不同就停下，后面的都不跑）
#     regression_drift/          回归二：第 66 节甲的配置里 5° 稳住的一条任务重跑，和第 66 节的记录逐步比（不同也停下）
#     integral/slope_{0,5,10}deg/  第三条线：第 67.4 节的 36 条（新模型、量自由漂移、不带 b、保留积分控制）
#     integral/exam/<组名>/        第四条线的考试：第 60 节的 18 条，五组
#     integral/expected/           重标误差范围用的 8 条（不是过关线）
#     route/default/、route/free_drift/   “连着走”：默认模型 + b + 积分控制；新模型 + 积分控制、不带 b
# 用法（在本工程根目录）：
#     bash data/20261229_run_scripts/thrust/loops.sh regression            只跑两条回归
#     bash data/20261229_run_scripts/thrust/loops.sh lines WORKERS         第三、四条线的闭环和重标范围用的那一组，跑完各自 collect、重标范围；
#                                                                         WORKERS = 第三条线同时做几条任务
#     bash data/20261229_run_scripts/thrust/loops.sh route NAME WORKERS    “连着走”的一遍；NAME = default 或 free_drift
# 启动：setsid nohup bash data/20261229_run_scripts/thrust/loops.sh lines 12 < /dev/null >> 日志文件 2>&1 &
# 换一版模型跑同一套（README 第 71 节）：环境变量 NAME = 配置名里的那一段（默认 free_drift；configs/closed_loop_NAME_*.json、
# configs/error_range_NAME.json、configs/closed_loop_route_thrust_NAME.json），OUT = 结果的文件夹（默认 data/20261229_thrust_loops）。
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=${OUT:-data/20261229_thrust_loops}
NAME=${NAME:-free_drift}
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

collected() {    # collected 文件夹：汇总一遍闭环（写 CLOSED_LOOP.json；重标范围要读它）
    $TORCH -B -m worldmodel.planner.closed_loop collect $OUT/$1/config.json $OUT/$1 > $OUT/$1/collect.log 2>&1
    echo "COLLECT $1 exit $? $(date -u +%FT%TZ)"
}

echo "STAGE_START $* $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
md5sum worldmodel/planner/*.py worldmodel/datagen/*.py worldmodel/model/*.py configs/closed_loop_${NAME}_*.json configs/closed_loop_route_thrust_*.json \
    configs/closed_loop_drift_slope_5deg.json configs/closed_loop_slope_regression.json configs/error_range_$NAME.json configs/site_server.json \
    $OUT/site.json inputs/helmet_vessel_rig_two_rings.json
if [ "$1" = regression ]; then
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
elif [ "$1" = lines ]; then
    ( for GROUP in back far across rounder move_reshape; do    # 考试和第三条线同时跑，一组接一组
          one integral/exam/$GROUP ${NAME}_exam_$GROUP 4
          collected integral/exam/$GROUP
      done
      one integral/expected ${NAME}_expected 8
      collected integral/expected ) &
    for TILT in 0 5 10; do
        one integral/slope_${TILT}deg ${NAME}_slope_${TILT}deg $2
    done
    wait
    $TORCH -B -m worldmodel.planner.error_range calibrate configs/error_range_$NAME.json > $OUT/error_range_calibrate.log 2>&1
    echo "ERROR_RANGE exit $? $(date -u +%FT%TZ)"
elif [ "$1" = route ]; then
    one route/$2 route_thrust_$2 $3
fi
echo "STAGE_DONE $* $(date -u +%FT%TZ)"
