#!/bin/bash
# “改动清单（第三轮）：找一种不带漩涡的办法搬动大团”改动 2 的分叉（用户同意以后跑）：130 微米一档现成的 4 个大团靶子起点上，
# configs/transport_forks.json 里的搬运做法各走 6 步。先把起点和做法列成清单（fork_states moves；起点的存档在上一轮的文件夹里，
# 清单的 prefix_dir 指着它），再成批跑分叉（generate forks，看护着同时跑 WORKERS 个；已经算完的跳过），最后汇总样本（collect、retake）。
# 用法（在本工程根目录）：bash data/20261220_run_scripts/transport_forks.sh OUT START_SET WORKERS [CODE ...]
#   OUT = 这一批的新文件夹；START_SET = coarse（64 个泡一个粒子的 4 个起点，主要的一批）或 fine（16 个泡一个粒子的同样 4 个，确认用）；
#   CODE = 只跑这几种做法（不写 = 8 种全跑）。
# 启动（主要的一批）：setsid nohup bash data/20261220_run_scripts/transport_forks.sh data/20261220_transport_forks coarse 24 < /dev/null >> /workspace/scratch/round3_20261220/transport_forks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=$1
SET=$2
WORKERS=$3
shift 3
L=/workspace/scratch/round3_20261220
mkdir -p $L $OUT
echo "BATCH_START $OUT $SET $* $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states moves configs/transport_forks.json $SET $OUT/FORK_STATES.json "$@"
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES.json $OUT $WORKERS >> $L/forks_$(basename $OUT).log 2>&1
echo "FORKS exit $? finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_$(basename $OUT).log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 16 > $L/retake_$(basename $OUT).log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
echo "BATCH_DONE $OUT $(date -u +%FT%TZ)"
