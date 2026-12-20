#!/bin/bash
# “改动清单（第二轮）”改动 2：造 160 微米一档的四个起点（清单里第 12–15 个，4 万个泡，64 个泡一个粒子）和 130 微米一档粗分组对照的四个
# （第 8–11 个，造在 data/20261219_large_targets_coarse_check）。造一个 4 万个泡的起点要 50 GB 上下的内存，所以分两路、每路一个接一个：
#   第一路：第 12 个 → 第 14 个；第二路：粗分组对照的四个（同时造）→ 第 13 个 → 第 15 个。
# 启动：setsid nohup bash data/20261219_run_scripts/round2/starts_queue.sh < /dev/null >> /workspace/scratch/round2_20261219/probe.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
P=data/20261219_run_scripts/round2/probe.sh
(bash $P 10 12; bash $P 10 14) &
(OUT=data/20261219_large_targets_coarse_check bash $P 3 8 9 10 11; bash $P 10 13; bash $P 10 15) &
wait
echo "QUEUE_DONE $(date -u +%FT%TZ)"
