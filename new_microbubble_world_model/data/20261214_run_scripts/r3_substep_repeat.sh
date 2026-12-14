#!/bin/bash
# wait for the first 3a launch to finish, then compute the six control runs (amplitude x 1.000001)
cd /workspace/new_microbubble_world_model
until grep -q RUNS_DONE /workspace/scratch/round3_20261214/substep.log; do sleep 10; done
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261214_round3_substep
export L=/workspace/scratch/round3_20261214/substep_logs
for one in "36 4" "43 1" "26 12" "34 7" "24 16" "16 18"; do echo "$one dt510_repeat"; done |
  xargs -P 6 -L 1 bash -c '$PY data/20261214_run_scripts/r3_substep.py run configs/site_server.json data/20261214_round2_batch $OUT $0 $1 $2 > $L/seed$0_step$1_$2.log 2>&1'
echo REPEAT_DONE
bash data/20261214_run_scripts/r3_substep_numbers.sh
