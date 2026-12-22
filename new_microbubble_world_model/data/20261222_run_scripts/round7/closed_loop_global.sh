#!/bin/bash
# README 第 55 节的闭环（“改动清单（第七轮）：先全局规划，再局部修正”）：同一份配置（configs/closed_loop_expected.json）、同一版模型
# （models/20261222_unit_tolerance）、同样 16 条任务（4 个没见过的 130 微米起点 × 变形、搬运 × 手工规则、模型），只是 plan.global 不同。
# 用法（在本工程根目录）：bash data/20261222_run_scripts/round7/closed_loop_global.sh GLOBAL OUT WORKERS
#   GLOBAL = two_stage（第一版规划器：先到位置、再修形状）或 search（第二版：用模型做图搜索）；OUT = 结果文件夹；WORKERS = 同时做几条任务。
# 这一遍实际用的配置写在 OUT/config.json（configs/closed_loop_expected.json 只加 plan.global 一项），CLOSED_LOOP.json 里也原样记着。
# 不规划的那一遍不重跑：就是第 54 节的 data/20261222_closed_loop_tolerance。
# 启动：setsid nohup bash data/20261222_run_scripts/round7/closed_loop_global.sh two_stage data/20261222_closed_loop_two_stage 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=$2
mkdir -p $OUT
echo "CLOSED_LOOP_START global=$1 $OUT $(date -u +%FT%TZ)"
[ -e $OUT/config.json ] || $TORCH -c "
import json, sys
cfg = json.load(open('configs/closed_loop_expected.json'))
cfg['plan']['global'] = sys.argv[1]
open(sys.argv[2] + '/config.json', 'w').write(json.dumps(cfg, indent=1, ensure_ascii=False) + '\n')
" $1 $OUT
$PY -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json $OUT/config.json $OUT $3 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
echo "CLOSED_LOOP_DONE $OUT $(date -u +%FT%TZ)"
