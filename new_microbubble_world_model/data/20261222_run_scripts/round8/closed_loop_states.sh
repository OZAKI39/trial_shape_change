#!/bin/bash
# README 第 56 节的闭环（“改动清单（第八轮）：规划只出状态，连推放进控制”）：同一份配置（configs/closed_loop_expected.json：默认的路标表、
# 界线 0.2、18 个候选）、同一版模型（models/20261222_unit_tolerance）、同样 16 条任务（4 个没见过的 130 微米起点 × 变形、搬运 × 手工规则、
# 模型），只改往前看几个动作和搬运的提前量。基线（看一个动作、提前量 40 微米）不重跑：就是第 55 节的 data/20261222_closed_loop_two_stage，
# 它也是在这台机器上算的。
# 用法（在本工程根目录）：bash data/20261222_run_scripts/round8/closed_loop_states.sh OUT WORKERS DEPTH [AHEAD_MIN_UM]
#   OUT = 结果文件夹；WORKERS = 同时做几条任务；DEPTH = 往前看几个动作（2 时 plan.score = running：每个动作之后都算分）；
#   AHEAD_MIN_UM = 提前量的下限（给了数 = 搬运的提前量按剩余距离自动调，不给 = 固定 40 微米）。
#   这一轮的三遍：B  … data/20261222_closed_loop_running 12 2；C  … data/20261222_closed_loop_lead 12 1 下限；
#                 D  … data/20261222_closed_loop_running_lead 12 2 下限（C、D 只在能力表说自动调成立时跑，下限取能力表的 ahead_min_um）。
# 这一遍实际用的配置写在 OUT/config.json，CLOSED_LOOP.json 里也原样记着。
# 启动：setsid nohup bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_running 12 2 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=$1
mkdir -p $OUT
echo "CLOSED_LOOP_START depth=$3 ahead_min_um=${4:-fixed} $OUT $(date -u +%FT%TZ)"
[ -e $OUT/config.json ] || $TORCH -c "
import json, sys
cfg = json.load(open('configs/closed_loop_expected.json'))
cfg['plan']['depth'] = int(sys.argv[2])
cfg['plan']['score'] = 'running' if cfg['plan']['depth'] > 1 else 'end'
if len(sys.argv) > 3:
    cfg['transport']['ahead_min_um'] = float(sys.argv[3])
open(sys.argv[1] + '/config.json', 'w').write(json.dumps(cfg, indent=1, ensure_ascii=False) + '\n')
" $OUT $3 $4
$PY -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json $OUT/config.json $OUT $2 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
echo "CLOSED_LOOP_DONE $OUT $(date -u +%FT%TZ)"
