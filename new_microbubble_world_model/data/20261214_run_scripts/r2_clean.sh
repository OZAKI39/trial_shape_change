#!/bin/bash
# 2026-12-14 第二轮补充：“干净的长段压不压得动”（改动 4 表里的一项）。48 条小批里“不加扰动、连着 10 步以上的线形段”按抽法
# 预计只有一两段，数不出来，所以另算四组，每组 16 条运行、每条 20 步：
#   全是设计步（share_choices = [1]）、都不加扰动（clean_probability = 1）、每一段都是 10 步（hold_steps_long = [10, 10]，一条运行两段）；
#   音调：drawn = 照现在的抽法每步抽（六成在 2 MHz 以上），fixed = 每步都是 2.75 MHz；
#   壁的强弱：s0 = 0（没有修正），s1 = 1（圆管公式的估计）。
# 种子取上一批（data/20261214_adjust_batch）里粒子 100–300 个的 16 条，其余设置同 configs/generator.json。
# 等 48 条小批里分段的两组算完（只剩粒子最多的三条各占一个进程）再开始，12 个进程同时算，合起来不超过 15 个。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export L=/workspace/scratch/round2_20261214
export OUT=data/20261214_round2_clean_holds
until grep -q "^28/28 " $L/batch_a.log && grep -q "^6/6 " $L/batch_b.log; do sleep 30; done
echo CLEAN_START $(date)
mkdir -p $L/clean_logs
for ARM in drawn_s0 drawn_s1 fixed_s0 fixed_s1; do
  for SEED in 7 13 15 16 19 23 24 26 27 30 31 34 37 39 43 46; do echo "$ARM $SEED"; done
done | xargs -P 12 -L 1 bash -c '$PY -m worldmodel.datagen.generate run configs/site_server.json $OUT/$0 $1 20 $L/clean_$0.json > $L/clean_logs/$0_$1.log 2>&1; echo "$0 $1 exit $?"'
for ARM in drawn_s0 drawn_s1 fixed_s0 fixed_s1; do $PY -m worldmodel.datagen.generate collect $OUT/$ARM; done
echo CLEAN_DONE $(date)
