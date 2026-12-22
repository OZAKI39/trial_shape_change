#!/bin/bash
# README 第 55 节：第二版规划器（plan.global = search）先单独量一次 —— 在一条任务的起点上只排第一份规划，不往下走。
# 用法（在本工程根目录）：bash data/20261222_run_scripts/round7/first_plan.sh OUT TASK
#   OUT = 结果文件夹；TASK = 任务的名字（清单定的是长的起点 1 的搬运任务 move_130071_model）。
# 做法：照 closed_loop_global.sh 写配置、列任务，然后对这一条任务启动一次 simulate（出起点的候选）、一次 control（排规划、挑第一个动作），
# 环境变量同 closed_loop run 给子进程设的。规划写在 OUT/tasks/TASK/plans/plan_XX.json；一份规划超过 plan.seconds_max 秒时 control 报错，本脚本退出码非 0。
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PYTHONFAULTHANDLER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY="/workspace/envs/microbubble/bin/python -B"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=$1
T=$OUT/tasks/$2
mkdir -p $OUT
echo "FIRST_PLAN_START $OUT $2 $(date -u +%FT%TZ)"
[ -e $OUT/config.json ] || $TORCH -c "
import json, sys
cfg = json.load(open('configs/closed_loop_expected.json'))
cfg['plan']['global'] = 'search'
open(sys.argv[1] + '/config.json', 'w').write(json.dumps(cfg, indent=1, ensure_ascii=False) + '\n')
" $OUT
$PY -W error::RuntimeWarning -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
$PY -m worldmodel.planner.closed_loop simulate configs/site_server.json $T >> $T/log.txt 2>&1
echo "SIMULATE exit $? $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop control $OUT/config.json $T configs/site_server.json >> $T/log.txt 2>&1
STATUS=$?
echo "CONTROL exit $STATUS $(date -u +%FT%TZ)"
[ $STATUS -eq 0 ] || exit $STATUS
$TORCH -c "
import json, sys, glob
for path in sorted(glob.glob(sys.argv[1] + '/plans/plan_*.json')):
    made = json.load(open(path))
    print(path, json.dumps({name: value for name, value in made.items() if name != 'waypoints'}))
" $T
echo "FIRST_PLAN_DONE $(date -u +%FT%TZ)"
