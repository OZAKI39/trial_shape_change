#!/bin/bash
# 2026-12-14 第三轮（大批生成前的改动清单）改动 3a：第二轮小批里挑出来的六个低音调的步（种子 步，步从 0 数），每一步算四遍：
# 小步 0.51 毫秒（原样）、同样小步但声源幅值乘 1.000001 的对照、0.255 毫秒、0.1275 毫秒。一遍一个进程，同时 15 个，慢的先算。
# 六步的挑法见 README 第 37 节：音调 1 MHz 以下、运行的粒子数 100–400 个、粒子位移的九成位数最大的五步（每条运行只取一步），
# 加上种子 36 被仿真器停下的那一步。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261214_round3_substep
export L=/workspace/scratch/round3_20261214/substep_logs
mkdir -p $L
for arm in dt1275 dt255 dt510 dt510_repeat; do
  for one in "36 4" "43 1" "26 12" "34 7" "24 16" "16 18"; do echo "$one $arm"; done
done | xargs -P 15 -L 1 bash -c '$PY data/20261214_run_scripts/r3_substep.py run configs/site_server.json data/20261214_round2_batch $OUT $0 $1 $2 > $L/seed$0_step$1_$2.log 2>&1'
echo RUNS_DONE
