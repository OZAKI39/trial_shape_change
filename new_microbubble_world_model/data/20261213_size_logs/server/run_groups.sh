#!/bin/bash
# “一组放几个泡”的对比（64、128 个一组，和 16 个一组那批同样的种子、同样的泡；configs/size_group_064.json、size_group_128.json），
# 之后机器空下来再计时。已经造好、算完的不重来。
cd /workspace/new_microbubble_world_model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
L=/workspace/scratch/size_test_20261213
build() { $PY -m worldmodel.planner.size starts configs/size_starts.json configs/site_server.json data/20261213_size_starts_group_$1 $2 $3 configs/size_group_$1.json >> $L/starts_group_$1.log 2>&1; }
date -u
# 16000 个泡的（一个要 9 GB 内存、约 8 分钟）先造，趁 16 个一组那批还占着 12 个核
build 064 2 16000 &
build 128 2 16000 &
wait
echo BIG_STARTS_BUILT; date -u
while pgrep -f "[w]orldmodel.planner.cycle run" > /dev/null; do sleep 15; done
echo FIRST_BATCH_DONE; date -u
build 064 7 2000,4000,7000,10000 &
build 128 7 2000,4000,7000,10000 &
wait
echo STARTS_BUILT; date -u
for G in 064 128; do
  D=data/20261213_size_starts_group_$G; T=data/20261213_size_test_group_$G
  [ -f $T/PLANS.npz ] || { $PY -m worldmodel.planner.size list configs/size_starts.json $D; $PY -m worldmodel.planner.cycle plan configs/size_cycle.json $D $D $T; } >> $L/list_group_$G.log 2>&1
  $PY -m worldmodel.planner.cycle run configs/site_server.json $D $T 15 >> $L/test_group_$G.log 2>&1
done
echo GROUP_TESTS_DONE; date -u
$PY -m worldmodel.planner.size timing configs/size_timing.json configs/site_server.json data/20261213_size_starts data/20261213_size_timing one_thread > $L/timing.log 2>&1
for G in 064 128; do
  $PY -m worldmodel.planner.size timing configs/size_timing.json configs/site_server.json data/20261213_size_starts_group_$G data/20261213_size_timing_group_$G one_thread > $L/timing_group_$G.log 2>&1
done
date -u
echo FINISHED
