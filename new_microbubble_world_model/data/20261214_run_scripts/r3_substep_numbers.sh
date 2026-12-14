#!/bin/bash
# 2026-12-14 第三轮改动 3a：r3_substep.sh 算完以后，汇总成 data/20261214_round3_substep/SUBSTEP.json（每一遍要重新跑一次跟踪程序）。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning data/20261214_run_scripts/r3_substep.py numbers data/20261214_round3_substep
echo NUMBERS_DONE
