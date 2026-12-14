#!/bin/bash
# 2026-12-14 第三轮补充：验收表“高音调的干净长段压到几倍”一行。48 条小批里“高音调、不加扰动、线形、压满 10 步”的段按抽法
# 预计只有两段，数不出来，所以照第二轮的做法另算两组，每组 16 条运行、每条 30 步：
#   全是设计步（share_choices = [1]）、都不加扰动（clean_probability = 1）、每一段都是 10 步（hold_steps_long = [10, 10]，一条运行三段）、
#   每一段都是高音调的那一类（trap_tone_probability = 1：每一步的音调在 2 MHz 及以上的 16 个里抽）；
#   壁的强弱：high_s0 = 0（没有修正），high_s1 = 1（圆管公式的估计）。
# 种子同第二轮另算的四组（粒子 100–300 个的 16 条），其余设置同 configs/generator.json。
# 等 48 条小批里分段的两组算完（只剩各占一个进程的大运行）再开始，10 个进程同时算，合起来不超过 15 个。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export L=/workspace/scratch/round3_20261214
export OUT=data/20261214_round3_clean_holds
until grep -q POOL_A_DONE $L/batch_a.log && grep -q POOL_B_DONE $L/batch_b.log; do sleep 30; done
echo CLEAN_START $(date)
mkdir -p $L/clean_logs
for ARM in high_s0 high_s1; do
  for SEED in 7 13 15 16 19 23 24 26 27 30 31 34 37 39 43 46; do echo "$ARM $SEED"; done
done | xargs -P 10 -L 1 bash -c '$PY -m worldmodel.datagen.generate run configs/site_server.json $OUT/$0 $1 30 data/20261214_run_scripts/r3_clean_$0.json > $L/clean_logs/$0_$1.log 2>&1; echo "$0 $1 exit $?"'
for ARM in high_s0 high_s1; do $PY -m worldmodel.datagen.generate collect $OUT/$ARM; done
echo CLEAN_DONE $(date)
