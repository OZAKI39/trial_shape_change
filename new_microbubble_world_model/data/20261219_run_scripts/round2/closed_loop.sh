#!/bin/bash
# “改动清单（第二轮）”改动 4：大团上的最小闭环（外推检验的关过了以后跑）。起点 = 大团靶子留着存档的起点：130 微米一档的四个
# （64 个泡一个粒子）、160 微米一档合格的两个，另加 160047（180.2 微米、长的，比这一档允许的上限大 2 %，没进外推检验的 B 组）；
# 清单用 both_tiers.py 接起来，写在 $OUT/STARTS.json。每个起点两个任务 × 三种控制器；模型 = configs/closed_loop.json
# 的 model_dirs。任务一条一条由 closed_loop run 做：仿真器的环境走一步，带 PyTorch 的环境看结果、挑下一步，文件交接。
# 中断以后把这个脚本原样再跑一遍就接着做。
# 启动：setsid nohup bash data/20261219_run_scripts/round2/closed_loop.sh 24 < /dev/null >> /workspace/scratch/round2_20261219/closed_loop.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261219_closed_loop
mkdir -p $OUT
echo "CLOSED_LOOP_START $(date -u +%FT%TZ)"
$PY data/20261219_run_scripts/round2/both_tiers.py data/20261219_large_targets_coarse_check/FORK_STATES.json data/20261219_large_targets/FORK_STATES.json $OUT/STARTS.json
$PY -m worldmodel.planner.closed_loop tasks configs/closed_loop.json $OUT/STARTS.json $OUT
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json configs/closed_loop.json $OUT $1 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect configs/closed_loop.json $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
echo "CLOSED_LOOP_DONE $(date -u +%FT%TZ)"
