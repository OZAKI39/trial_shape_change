#!/bin/bash
# README 第 56 节，改动 3 的第一步（“改动清单（第八轮）：规划只出状态，连推放进控制”）：搬运的提前量 10、20、30 微米 × 四个方向，在 12 个
# 进训练的 130 微米起点上各连做三次（每个分叉 6 步，候选 111–122；configs/lead_forks.json），一共 144 个分叉；汇总成样本，再和同样
# 12 个起点上已有的提前量 40 微米的 48 个分叉一起算能力表（判据 T1–T4、提前量的下限）。只算分叉，不训练；4 个检验起点不碰。
# 用法（在本工程根目录）：bash data/20261222_run_scripts/round8/lead_forks.sh WORKERS
# 启动：setsid nohup bash data/20261222_run_scripts/round8/lead_forks.sh 28 < /dev/null >> /workspace/scratch/round8_20261222/lead_forks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261222_lead_forks
L=/workspace/scratch/round8_20261222
mkdir -p $L $OUT
echo "LEAD_FORKS_START $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.fork_states moves configs/lead_forks.json large_130 $OUT/FORKS_large_130.json
$PY -m worldmodel.planner.fork_states moves configs/lead_forks.json train_130 $OUT/FORKS_train_130.json
for LIST in $OUT/FORKS_large_130.json $OUT/FORKS_train_130.json; do
    $PY -m worldmodel.datagen.generate forks configs/site_server.json $LIST $OUT $1 >> $L/forks_lead.log 2>&1
    echo "FORKS $LIST finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
done
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_lead.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 16 > $L/retake_lead.log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.transport capability configs/lead_forks.json $OUT > $L/capability.log 2>&1
echo "CAPABILITY exit $? $(date -u +%FT%TZ)"
echo "LEAD_FORKS_DONE $(date -u +%FT%TZ)"
