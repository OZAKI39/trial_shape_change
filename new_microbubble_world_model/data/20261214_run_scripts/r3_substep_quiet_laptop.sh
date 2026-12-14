#!/bin/bash
# 2026-12-14 第三轮改动 3a 的补充（声源幅值乘 0.316、0.1 的那几遍，设置同 r3_substep_quiet.sh）在笔记本上的备份：
# 服务器登录不上时在本地也算一遍。和笔记本上的 48 条小批同时算，内存有限，只开 2 个进程。
# 写进 data/20261214_round3_substep（那里已有从服务器取回的原样音量的四遍）；服务器恢复以后以服务器算的为准。
cd /home/lzy/projects/new_microbubble_world_model
export PYTHONPATH=.:/home/lzy/projects/new_microbubble_aggregation:/home/lzy/projects/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/home/lzy/projects/new_microbubble_aggregation/.venv/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261214_round3_substep
export L=data/20261214_run_logs/r3_laptop_logs
mkdir -p $L
for arm in quiet32_dt510 quiet32_repeat quiet32_dt255 quiet10_dt510 quiet10_repeat quiet10_dt255; do
  for one in "36 4" "43 1" "26 12" "34 7" "24 16" "16 18"; do echo "$one $arm"; done
done | xargs -P 2 -L 1 bash -c '$PY data/20261214_run_scripts/r3_substep.py run configs/site_laptop.json data/20261214_round2_batch $OUT $0 $1 $2 > $L/substep_seed$0_step$1_$2.log 2>&1; echo "$0 $1 $2 exit $?"'
echo QUIET_DONE $(date)
$PY data/20261214_run_scripts/r3_substep.py numbers $OUT
echo NUMBERS_DONE
