#!/bin/bash
# 2026-12-18 之二的改动清单，改动 3 的后续（用户 12-18 同意“生成更多的训练数据”）：数据量—准确率曲线从 192 条到 384 条训练运行时
# 整段误差还在明显变小，所以再造 384 条训练运行，把训练运行翻倍到 768 条，只重训形状小网络（模型 B、档次头都不动），
# 在第 45 节的 168 个测试段上和现在的三个小网络成对比较。
# 设置：configs/generator.json，和第 38 节那一批（data/20261215_pretrain_512）后算的 459 条、第 45 节那一批相同（造样本用到的
# 78 个文件的对照见 train_record.json），每条 30 步。
# 种子：512–1023 里除以 8 余 0–5 的 384 个。照模型配置的划分规则（余 6 验证、余 7 测试、其余训练），新运行全落在训练组里；
# 同一段种子里余 6、余 7 的 128 条是第 45 节已经算过的检验运行，不重算。
# 算法同 check_batch.sh：每条运行一个进程（generate batch SEED SEED+1 1）、一份日志；按起始状态里泡的总数排序，快核一路（CPU 0–15，
# 同时 8 条）从泡最多的往下取，慢核一路（CPU 16–31，同时 16 条）从泡最少的往上取；每一路取一条运行之前先建 claims/种子 这个空文件夹，
# 建成了才算。中断以后把这个脚本原样再跑一遍就接着算（已经有 RUN.json 的运行不再算，没算完的从存档接着算）。
# 算完以后：
#   1. 新的 384 条自己 collect、retake（$OUT）；
#   2. 合起来的一份（$BOTH）：runs 里是原来 512 条和新的 384 条的链接，collect、retake；训练运行 768 条，验证、测试运行还是原来的
#      64 + 64 条（第 45 节只用来检验的 256 条不放进来，挑“验证误差最小的那一遍”用的验证样本和原来一样）；再查原来 512 条的部分
#      和 data/20261215_pretrain_512 的两个样本文件逐位相同；
#   3. 三个形状小网络（第 43 节的配置，种子 K 配模型 B 种子 K）在 $BOTH 上用全部 768 条训练运行重训，种子 0、1、2 一个接一个
#      （第一个顺便把声场缓存写进 $BOTH，不让几个进程同时写），输出是数据量—准确率曲线的第四个点 runs200；
#   4. 每个新小网络在第 45 节合起来的数据上做整段检验（check_holds --largest-fraction-min 0.5，一次连推），
#      再和 384 条训练运行的三个（runs100）成对比较（compare_holds，差 = 768 条 − 384 条）。
# 启动（在本工程根目录，租的机器上）：
#   mkdir -p /workspace/scratch/train_20261218
#   setsid nohup bash data/20261218_run_scripts/train_batch.sh < /dev/null >> /workspace/scratch/train_20261218/train_batch.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
export OUT=data/20261218_train_runs
BOTH=data/20261218_train_runs_with_512
CHECK=data/20261218_check_runs_with_512
HERE=models/20261218_held_steps/learning_curve
KIND=field_no_plates_shape_net
export L=/workspace/scratch/train_20261218
mkdir -p $OUT/runs $L/runs $L/claims $HERE/logs
echo BATCH_START $(date -u)
cp data/20261218_run_scripts/train_record.json $OUT/BATCH_RECORD.json
echo FINISHED_BEFORE $(ls $OUT/runs/*/RUN.json 2> /dev/null | wc -l)
[ -s $L/order.txt ] || $PY data/20261215_run_scripts/pretrain_order.py configs/site_server.json 512 1024 | awk '$1 % 8 < 6' > $L/order.txt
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
for FOLDER in $OUT/runs/run_*; do ln -sfn ../../20261218_train_runs/runs/$(basename $FOLDER) $BOTH/runs/; done
$PY -m worldmodel.datagen.generate collect $BOTH
$PY -m worldmodel.datagen.generate retake $BOTH 24
$PY data/20261218_run_scripts/same_old_part.py data/20261215_pretrain_512 $BOTH 512 || { echo OLD_PART_DIFFERS $(date -u); exit 1; }
echo BOTH_DATASET_DONE $(date -u)

for K in 0 1 2; do
  NAME=${KIND}_runs200_seed$K
  PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.model.shape_net models/20261217_shape_net/configs/shape_net_seed$K.json $BOTH \
      models/20261215_field/field_no_plates_seed$K $HERE/$NAME --train-runs-fraction 1 > $HERE/logs/$NAME.train.log 2>&1 \
  && PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.model.check_holds $HERE/$NAME $CHECK --largest-fraction-min 0.5 \
      > $HERE/logs/$NAME.check_holds_scope.log 2>&1
  echo $NAME exit $? $(date -u)
done
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.model.compare_holds $HERE/COMPARE_HOLDS_runs100_to_200.json \
    --old $HERE/${KIND}_runs100_seed0 $HERE/${KIND}_runs100_seed1 $HERE/${KIND}_runs100_seed2 \
    --new $HERE/${KIND}_runs200_seed0 $HERE/${KIND}_runs200_seed1 $HERE/${KIND}_runs200_seed2 > $HERE/logs/compare_holds_runs100_to_200.log 2>&1
echo COMPARE_HOLDS exit $? $(date -u)
echo BATCH_DONE $(date -u)
