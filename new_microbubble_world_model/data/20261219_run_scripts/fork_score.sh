#!/bin/bash
# 成批计算里 fork_test score 被系统的“浮点异常”信号（SIGFPE）停掉以后的重跑：开着 PYTHONFAULTHANDLER（信号来了把 Python 的调用栈写进日志），
# 先重跑 same（修了“两边的主团都没了”这一种的比法），再重跑 score。日志写到 $L/same_2.log、$L/score_2.log，原来的 same.log、score.log 不动。
# 启动：setsid nohup bash data/20261219_run_scripts/fork_score.sh < /dev/null >> /workspace/scratch/fork_20261219/fork_score.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261219_fork_test
FIG=figures/20261219_fork_test
L=/workspace/scratch/fork_20261219
export PYTHONFAULTHANDLER=1
echo SCORE_START $(date -u)
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.planner.fork_test same configs/fork_test.json $OUT/FORK_STATES.json $OUT $FIG/FORK_SAME.json > $L/same_2.log 2>&1
echo SAME exit $? $(date -u)
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.planner.fork_test score configs/fork_test.json $OUT/FORK_STATES.json $OUT $FIG > $L/score_2.log 2>&1
echo SCORE exit $? $(date -u)
echo SCORE_DONE $(date -u)
