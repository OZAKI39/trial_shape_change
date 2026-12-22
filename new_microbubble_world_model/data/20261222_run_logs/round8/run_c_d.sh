#!/bin/bash
# 第八轮：用户 12-22 同意以后补跑的两遍闭环（只报告、不改默认）：搬运的提前量按离当前路标还差多远自动调，下限 10 微米。
# C = 看一个动作；D = 看两个动作、每个动作之后都算分。一遍跑完再跑下一遍。
cd /workspace/new_microbubble_world_model || exit 1
bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_lead 12 1 10
bash data/20261222_run_scripts/round8/closed_loop_states.sh data/20261222_closed_loop_running_lead 12 2 10
echo "ALL_DONE $(date -u +%FT%TZ)"
