#!/bin/bash
# “改动清单（第二轮）”改动 2 的分叉（用户 12-20 同意以后跑）：把造好了的大团靶子列成清单（fork_states targets），每个起点上 14 种声阱
# 各走 6 步（generate forks，看护着同时跑 WORKERS 个；已经算完的跳过），再汇总样本（collect、retake）。起点后来又多造了几个时，
# 把这个脚本原样再跑一遍：清单只往后加，前面起点的序号不变。
# 用法（在本工程根目录）：bash data/20261219_run_scripts/round2/targets_batch.sh OUT ROLE WORKERS
#   OUT = 这一批的文件夹；ROLE = configs/large_targets.json 里哪一类靶子（target，或者粗分组对照的 coarse_check）。
# 启动：setsid nohup bash data/20261219_run_scripts/round2/targets_batch.sh data/20261219_large_targets target 24 < /dev/null >> /workspace/scratch/round2_20261219/targets_batch.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=$1
L=/workspace/scratch/round2_20261219
echo "BATCH_START $OUT $2 $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states targets configs/large_targets.json $OUT $OUT/FORK_STATES.json $2
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES.json $OUT $3 >> $L/forks_$(basename $OUT).log 2>&1
echo "FORKS exit $? finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_$(basename $OUT).log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 16 > $L/retake_$(basename $OUT).log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
echo "BATCH_DONE $OUT $(date -u +%FT%TZ)"
