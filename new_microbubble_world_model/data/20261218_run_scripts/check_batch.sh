#!/bin/bash
# 2026-12-18 多算一批只用来检验的运行（用户 12-18 同意“生成更多的数据”）：把测试段、验证段从四五十段加到一两百段，再看默认模型
# （带档次头的模型）的“概率偏向变长”是不是真的、档次范围的 90 % 稳不稳。模型不重训。
# 设置：configs/generator.json，和第 38 节那一批（data/20261215_pretrain_512）后算的 459 条相同（造样本用到的 78 个文件的对照见
# check_record.json），每条 30 步。
# 种子：512–1535 里除以 8 余 6 和余 7 的 256 个。照模型配置的划分规则（余 6 验证、余 7 测试），新运行全落在验证组和测试组里，
# 训练组一条不加。
# 算法同第 38 节：每条运行一个进程（generate batch SEED SEED+1 1）、一份日志；按起始状态里泡的总数排序，快核一路（CPU 0–15，
# 同时 8 条）从泡最多的往下取，慢核一路（CPU 16–31，同时 16 条）从泡最少的往上取；每一路取一条运行之前先建 claims/种子 这个空文件夹，
# 建成了才算。中断以后把这个脚本原样再跑一遍就接着算（已经有 RUN.json 的运行不再算，没算完的从存档接着算）。
# 算完以后：
#   1. 新的 256 条自己 collect、retake（$OUT）；
#   2. 合起来的一份（$BOTH）：runs 里放指向原来 512 条和新 256 条运行文件夹的链接，collect、retake；原来 512 条的部分要和
#      原来的样本文件逐位相同（same_old_part.py），对不上就停在这里；
#   3. 默认模型三个种子在合起来的一份上做带范围的整段检验（check_holds），结果写进 $HERE 下面的三个文件夹（里面只有指向默认模型
#      文件的链接，正式的检验结果不动），再合抽（check_levels）。
# 启动（断开登录不会停）：
#   mkdir -p /workspace/scratch/check_20261218
#   setsid nohup bash data/20261218_run_scripts/check_batch.sh < /dev/null >> /workspace/scratch/check_20261218/check_batch.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
export OUT=data/20261218_check_runs
BOTH=data/20261218_check_runs_with_512
HERE=models/20261218_check_runs
export L=/workspace/scratch/check_20261218
mkdir -p $OUT/runs $L/runs $L/claims
echo BATCH_START $(date -u)
cp data/20261218_run_scripts/check_record.json $OUT/BATCH_RECORD.json
echo FINISHED_BEFORE $(ls $OUT/runs/*/RUN.json 2> /dev/null | wc -l)
[ -s $L/order.txt ] || $PY data/20261215_run_scripts/pretrain_order.py configs/site_server.json 512 1536 | awk '$1 % 8 >= 6' > $L/order.txt
echo ORDERED $(wc -l < $L/order.txt)
rmdir $L/claims/* 2> /dev/null
one() {
  [ -e $OUT/runs/$(printf "run_%06d" $1)/RUN.json ] && return 0
  mkdir $L/claims/$1 2> /dev/null || return 0
  $PY -m worldmodel.datagen.generate batch configs/site_server.json $OUT $1 $(($1 + 1)) 1 >> $L/runs/run_$1.log 2>&1
}
export -f one
cut -d' ' -f1 $L/order.txt | taskset -c 0-15 xargs -P 8 -I{} bash -c 'one {}' &
tac $L/order.txt | cut -d' ' -f1 | taskset -c 16-31 xargs -P 16 -I{} bash -c 'one {}' &
wait
echo RUNS_DONE $(date -u)
$PY -m worldmodel.datagen.generate collect $OUT
$PY -m worldmodel.datagen.generate retake $OUT 24
echo NEW_DATASET_DONE $(date -u)

mkdir -p $BOTH/runs
for FOLDER in data/20261215_pretrain_512/runs/run_*; do ln -sfn ../../20261215_pretrain_512/runs/$(basename $FOLDER) $BOTH/runs/; done
for FOLDER in $OUT/runs/run_*; do ln -sfn ../../20261218_check_runs/runs/$(basename $FOLDER) $BOTH/runs/; done
$PY -m worldmodel.datagen.generate collect $BOTH
$PY -m worldmodel.datagen.generate retake $BOTH 24
$PY data/20261218_run_scripts/same_old_part.py data/20261215_pretrain_512 $BOTH 512 || { echo OLD_PART_DIFFERS $(date -u); exit 1; }
echo BOTH_DATASET_DONE $(date -u)

for K in 0 1 2; do
  D=$HERE/field_no_plates_shape_levels_seed$K
  mkdir -p $D
  for NAME in shape_net.pt level_head.pt BASE.json; do ln -sfn ../../20261218_shape_levels/field_no_plates_shape_levels_seed$K/$NAME $D/$NAME; done
  PYTHONPATH=. taskset -c 0-7 $TORCH -B -m worldmodel.model.check_holds $D $BOTH --largest-fraction-min 0.5 > $L/check_holds_seed$K.log 2>&1
  echo CHECK_HOLDS_SEED$K exit $? $(date -u)
done
PYTHONPATH=. taskset -c 0-7 $TORCH -B -m worldmodel.model.check_levels $HERE $HERE/field_no_plates_shape_levels_seed0 $HERE/field_no_plates_shape_levels_seed1 \
    $HERE/field_no_plates_shape_levels_seed2 --largest-fraction-min 0.5 > $L/check_levels.log 2>&1
echo CHECK_LEVELS exit $? $(date -u)
echo BATCH_DONE $(date -u)
