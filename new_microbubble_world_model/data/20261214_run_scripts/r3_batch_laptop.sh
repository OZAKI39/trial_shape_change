#!/bin/bash
# 2026-12-14 第三轮（大批生成前的改动清单）第 3 步在笔记本上的备份：服务器 21:07（笔记本的钟）起登录不上，
# 照“服务器连不上就在本地跑”的规矩，把同样的 48 条（种子 0–47，每条 30 步，configs/generator.json 现在的设置）在笔记本上也算一遍，
# 接着算另算的两组“高音调的干净长段”（设置同 r3_clean.sh）。笔记本内存只有 8 GB，同时只算 6 条；
# 种子按粒子数从多到少排（第二轮那一批的粒子数，同样的种子起始状态相同），粒子最多的先算，免得拖在最后。
# 写到带 _laptop 的文件夹里，不和服务器上那一份混在一起。
cd /home/lzy/projects/new_microbubble_world_model
export PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation:/home/lzy/projects/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/home/lzy/projects/new_microbubble_aggregation/.venv/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261214_round3_batch_laptop
export CLEAN=data/20261214_round3_clean_holds_laptop
export L=data/20261214_run_logs/r3_laptop_logs
mkdir -p $L
echo BATCH_START $(date)
for SEED in 41 28 38 4 6 9 8 21 2 12 22 20 3 47 0 36 29 43 19 26 34 23 15 24 13 46 30 16 37 27 7 31 39 45 42 17 33 14 25 11 5 18 40 32 35 10 44 1; do echo $SEED; done \
  | xargs -P 6 -L 1 bash -c '$PY -m worldmodel.datagen.generate run configs/site_laptop.json $OUT $0 > $L/batch_$0.log 2>&1; echo "run $0 exit $? $(date +%H:%M:%S)"'
echo RUNS_DONE $(date)
$PY -m worldmodel.datagen.generate collect $OUT
echo COLLECT_DONE
$PY -m worldmodel.datagen.generate retake $OUT 6
echo BATCH_DONE $(date)
for ARM in high_s0 high_s1; do
  for SEED in 7 13 15 16 19 23 24 26 27 30 31 34 37 39 43 46; do echo "$ARM $SEED"; done
done | xargs -P 6 -L 1 bash -c '$PY -m worldmodel.datagen.generate run configs/site_laptop.json $CLEAN/$0 $1 30 data/20261214_run_scripts/r3_clean_$0.json > $L/clean_$0_$1.log 2>&1; echo "$0 $1 exit $?"'
for ARM in high_s0 high_s1; do $PY -m worldmodel.datagen.generate collect $CLEAN/$ARM; done
echo CLEAN_DONE $(date)
