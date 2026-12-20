#!/bin/bash
# “改动清单（第二轮）”改动 2 的试跑：探路造的一个起点上把 14 种声阱各走 6 步（generate forks），写到临时文件夹，不进正式的那一批。
# 用法：bash data/20261219_run_scripts/round2/trial_forks.sh NAME TARGETS_JSON WORKERS
#   NAME = 这次试跑的名字（临时文件夹 /workspace/scratch/round2_20261219/NAME）；TARGETS_JSON = 只把要试的起点标成 role = target 的清单。
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=/workspace/scratch/round2_20261219/$1
mkdir -p $OUT
ln -sfn /workspace/new_microbubble_world_model/data/20261219_large_targets/prefix $OUT/prefix
echo TRIAL_START $1 $(date -u +%FT%TZ)
$PY -m worldmodel.planner.fork_states targets $2 $OUT $OUT/FORK_STATES.json
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES.json $OUT $3 > $OUT/forks.log 2>&1
echo FORKS exit $? finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)
$PY -m worldmodel.datagen.generate collect $OUT > $OUT/collect.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 8 > $OUT/retake.log 2>&1
echo TRIAL_DONE $(date -u +%FT%TZ)
