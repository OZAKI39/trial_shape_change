#!/bin/bash
# README 第 52 节，改动 4 的第 2–5 步和第 6 步的数据（train_starts.sh 以后跑；实际是第 53 节那一轮跑的，文件夹按那一轮的日期起名）：
# 15 个进训练的大团起点各出一份候选，三份模型打分、挑 48 + 16 个分叉（planner/pick.py；挑之前模型的回答存在 PICKED.json），每个分叉照常算 6 步、
# 汇总样本，算判据 4-1（JUDGED.json）；再把原来的训练数据和这 64 个分叉汇总到一个新文件夹（runs 里都是链接），collect、retake，
# 核对不是分叉的那些行和 data/20261218_train_runs_with_512 逐个数相同。
# 原来的训练数据 = configs/pick_forks.json 的 computed_data（算过的分叉从它里面认，新的一份也在它上面加：
# 第 53 节的台阶二做过，它是 data/20261221_train_runs_with_two_step_forks）。
# 用法（在本工程根目录）：bash data/20261220_run_scripts/round4/picked_forks.sh WORKERS
# 启动：setsid nohup bash data/20261220_run_scripts/round4/picked_forks.sh 20 < /dev/null >> /workspace/scratch/round5_20261221/picked_forks.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261221_picked_forks
OLD=$($TORCH -c "import json; print(json.load(open('configs/pick_forks.json'))['computed_data'])")
ALL=data/20261221_train_runs_with_picked_forks
L=/workspace/scratch/round5_20261221
mkdir -p $L $OUT
echo "PICKED_FORKS_START old=$OLD $(date -u +%FT%TZ)"
$PY -m worldmodel.planner.pick offers configs/pick_forks.json configs/site_server.json $OUT > $L/pick_offers.log 2>&1
echo "OFFERS exit $? starts $(ls $OUT/offers/*/OFFER.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.pick score configs/pick_forks.json $OUT > $L/pick_score.log 2>&1
echo "SCORE exit $? $(date -u +%FT%TZ)"
[ -e $OUT/PICKED.json ] || exit 1
for LIST in $OUT/FORKS_*.json; do
    $PY -m worldmodel.datagen.generate forks configs/site_server.json $LIST $OUT $1 >> $L/forks_picked.log 2>&1
done
echo "FORKS finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt 2> /dev/null | wc -l) $(date -u +%FT%TZ)"
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect_picked.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 8 > $L/retake_picked.log 2>&1
echo "DATASET exit $? $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.pick judged configs/pick_forks.json $OUT > $L/pick_judged.log 2>&1
echo "JUDGED exit $? $(date -u +%FT%TZ)"
mkdir -p $ALL/runs
for SOURCE in $OLD $OUT; do
    for FOLDER in $SOURCE/runs/run_*; do ln -sfn $(readlink -f $FOLDER) $ALL/runs/$(basename $FOLDER); done
    echo "LINKED $SOURCE total $(ls $ALL/runs | wc -l)"
done
taskset -c 0-15 $PY -m worldmodel.datagen.generate collect $ALL > $L/train_collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
taskset -c 0-15 $PY -m worldmodel.datagen.generate retake $ALL 16 > $L/train_retake.log 2>&1
echo "RETAKE exit $? $(date -u +%FT%TZ)"
$PY data/20261219_run_scripts/round2/same_old_rows.py data/20261218_train_runs_with_512 $ALL
echo "SAME_OLD_ROWS exit $? $(date -u +%FT%TZ)"
echo "PICKED_FORKS_DONE $(date -u +%FT%TZ)"
