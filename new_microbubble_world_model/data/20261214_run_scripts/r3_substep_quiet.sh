#!/bin/bash
# 2026-12-14 第三轮改动 3a 的补充：同样的六个低音调步，把声源幅值乘 0.316 和 0.1（声压弱的步），各算三遍
# （小步 0.51 毫秒、同样小步但幅值再乘 1.000001 的对照、0.255 毫秒）。和 48 条小批同时算，所以只开 3 个进程。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261214_round3_substep
export L=/workspace/scratch/round3_20261214/substep_logs
for arm in quiet32_dt255 quiet32_dt510 quiet32_repeat quiet10_dt255 quiet10_dt510 quiet10_repeat; do
  for one in "36 4" "43 1" "26 12" "34 7" "24 16" "16 18"; do echo "$one $arm"; done
done | xargs -P 3 -L 1 bash -c '$PY data/20261214_run_scripts/r3_substep.py run configs/site_server.json data/20261214_round2_batch $OUT $0 $1 $2 > $L/seed$0_step$1_$2.log 2>&1'
echo QUIET_DONE
bash data/20261214_run_scripts/r3_substep_numbers.sh
