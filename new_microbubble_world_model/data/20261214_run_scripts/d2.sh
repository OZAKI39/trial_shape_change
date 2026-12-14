#!/bin/bash
# 2026-12-14 调整清单 D2：改完生成器以后的小批试算（种子 0–47，每条 20 步），之前先量 250 个粒子的团一个仿真小步多久。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
# 计时：单线程，趁别的都没在算的时候量
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  $PY -m worldmodel.planner.size timing configs/size_timing_adjust.json configs/site_server.json data/20261213_size_starts data/20261214_adjust_timing one_thread
echo TIMING_DONE
# 小批试算
OUT=data/20261214_adjust_batch
$PY -m worldmodel.datagen.generate batch configs/site_server.json $OUT 0 48 15
$PY -m worldmodel.datagen.generate collect $OUT
echo BATCH_DONE
$PY -m worldmodel.datagen.generate retake $OUT 15
echo D2_DONE
