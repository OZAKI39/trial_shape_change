#!/bin/bash
# 几套分叉接着算：bash data/20261229_run_scripts/thrust/chain.sh WORKERS SET [SET ...]（每一套就是一次 forks.sh）。
# 启动：setsid nohup bash data/20261229_run_scripts/thrust/chain.sh 16 large_a large_b exam < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
WORKERS=$1
shift
for SET in "$@"; do
    bash data/20261229_run_scripts/thrust/forks.sh $SET $WORKERS
done
echo "CHAIN_DONE $* $(date -u +%FT%TZ)"
