#!/bin/bash
# 2026-12-14 第三轮改动 3b 的检验：第二轮小批里种子 36 的运行在第 5 步（0.3 MHz 的随机步）被仿真器的 PRETRAIN_OVERLAP 停下。
# 用现在的程序把这条运行照第二轮的抽法重跑一遍：20 步；总音量全取 1（r3_seed36_retry.json 把 full_probability 写成 1，旋钮就和
# 第二轮逐位相同）；这条运行的前 5 步都是随机步，所以到出事的那一步为止和第二轮是同一条运行。现在配置里有 overlap_halvings = 2，
# 出事的那一步应该用减半的小步重算，整条运行走完。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning -m worldmodel.datagen.generate run configs/site_server.json \
  data/20261214_round3_checks/seed36_retry 36 20 data/20261214_run_scripts/r3_seed36_retry.json
echo SEED36_DONE
