#!/bin/bash
# “加快预训练数据生成的改动清单（12-15）”改动 5 的对照：算 accel_candidates.py 的一遍。
# 在租的那台机器上、试验用的两份拷贝里算（/workspace/scratch/accel_20261215/ 下的 sim_candidates = 仿真器，wm_candidates = 本工程的
# worldmodel、configs、inputs 和用到的三条第二轮小批的运行；site_candidates.json 的 simulator_root 指向那份仿真器拷贝），
# 一遍一个进程，一个核，各遍一个接一个算（绑在 CPU 8–15 上：taskset -c 8-15 bash accel_candidates_arm.sh …）。
# 用法：accel_candidates_arm.sh OUT_NAME SEED STEP ARM（OUT_NAME：before = 仿真器的接触步还没改时算的，runs = 改了以后）
B=/workspace/scratch/accel_20261215
cd $B/wm_candidates
export PYTHONPATH=$B/wm_candidates:$B/sim_candidates:/workspace/new_microbubble_experiment/experiment/microbubble_tracking:$B/wm_candidates/data/20261214_run_scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning data/20261215_run_scripts/accel_candidates.py run $B/candidates/site_candidates.json \
  data/20261214_round2_batch $B/candidates/$1 $2 $3 $4 > $B/candidates/logs/$1_seed$2_step$3_$4.log 2>&1
echo DONE $1 $2 $3 $4 $?
