#!/bin/bash
# README 第 54 节的闭环（“改动清单（第六轮）：小的掉块不算出事，控制器多看一个动作”改动 3）：同一份配置（configs/closed_loop_expected.json：
# 分裂带容差 split_max）、同一版模型、同样 16 条任务（4 个没见过的 130 微米起点 × 变形、搬运 × 手工规则、模型），只是模型往前看几个动作不同。
# 用法（在本工程根目录）：bash data/20261222_run_scripts/round6/closed_loop_depth.sh DEPTH MODEL_DIR OUT WORKERS
#   DEPTH = 1（只看一个动作）或 2（看两个）；MODEL_DIR = 一版整体模型的文件夹（用它的 seed0–2/combined）；OUT = 结果文件夹；WORKERS = 同时做几条任务。
# 这一遍实际用的配置写在 OUT/config.json（configs/closed_loop_expected.json 只改 plan.depth 和 model_dirs 两项），CLOSED_LOOP.json 里也原样记着。
# 启动：setsid nohup bash data/20261222_run_scripts/round6/closed_loop_depth.sh 2 models/20261222_unit_tolerance data/20261222_closed_loop_ahead 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=$3
mkdir -p $OUT
echo "CLOSED_LOOP_START depth=$1 model=$2 $OUT $(date -u +%FT%TZ)"
[ -e $OUT/config.json ] || $TORCH -c "
import json, sys
cfg = json.load(open('configs/closed_loop_expected.json'))
cfg['plan']['depth'] = int(sys.argv[1])
cfg['model_dirs'] = [f'{sys.argv[2]}/seed{k}/combined' for k in range(3)]
open(sys.argv[3] + '/config.json', 'w').write(json.dumps(cfg, indent=1, ensure_ascii=False) + '\n')
" $1 $2 $OUT
$PY -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json $OUT/config.json $OUT $4 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
echo "CLOSED_LOOP_DONE $OUT $(date -u +%FT%TZ)"
