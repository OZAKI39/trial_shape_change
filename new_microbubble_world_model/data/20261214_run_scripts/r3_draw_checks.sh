#!/bin/bash
# 2026-12-14 第三轮：抽法的核对（r3_draw_checks.py 的说明），不跑仿真。改动前的 helmet.py 是上传新程序时另存在 scratch 里的那一份。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning data/20261214_run_scripts/r3_draw_checks.py configs/site_server.json \
  /workspace/scratch/round3_20261214/backup_before/new_microbubble_world_model/worldmodel/datagen/helmet.py data/20261214_round3_checks/DRAW_CHECKS.json
echo DRAW_CHECKS_DONE
