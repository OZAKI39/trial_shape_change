#!/bin/bash
# “改动清单（第三轮）”改动 3：大团上换了候选和手工规则以后的最小闭环（改动 2 有做法“能用”以后跑）。起点 = 130 微米一档 64 个泡一个粒子的
# 4 个大团靶子（上一轮造好、留着存档的；清单用上一轮写的 data/20261219_large_targets_coarse_check/FORK_STATES.json）。两个任务 × 三种控制器
# = 24 条；配置 configs/closed_loop_no_swirl.json（点形的 6 种候选不用，加上搬运的四个候选，手工规则变圆改用线形声阱）。
# 任务一条一条由 closed_loop run 做：仿真器的环境走一步（搬运的动作连着走两步），带 PyTorch 的环境看结果、挑下一步，文件交接。
# 中断以后把这个脚本原样再跑一遍就接着做。
# 启动：setsid nohup bash data/20261220_run_scripts/closed_loop.sh 12 < /dev/null >> /workspace/scratch/round3_20261220/closed_loop.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261220_closed_loop
mkdir -p $OUT
echo "CLOSED_LOOP_START $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.closed_loop tasks configs/closed_loop_no_swirl.json data/20261219_large_targets_coarse_check/FORK_STATES.json $OUT
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json configs/closed_loop_no_swirl.json $OUT $1 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect configs/closed_loop_no_swirl.json $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
echo "CLOSED_LOOP_DONE $(date -u +%FT%TZ)"
