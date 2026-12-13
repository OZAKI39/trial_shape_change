#!/bin/bash
# “团的大小”测试（configs/size_starts.json、size_cycle.json、size_cycle_large.json、size_timing.json）。
# 先算笔记本上造好的 24 个起点（2000–10000 个泡），同时造 16000、24000 个泡的起点，造好、前一批算完以后再算它们，
# 最后机器空下来计时。已经算完、造好的都不重来，中途断了再跑一遍就接着算。
cd /workspace/new_microbubble_world_model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
S=data/20261213_size_starts
LOG=/workspace/scratch/size_test_20261213
date -u
[ -f data/20261213_size_test/PLANS.npz ] || { $PY -m worldmodel.planner.size list configs/size_starts.json $S; $PY -m worldmodel.planner.cycle plan configs/size_cycle.json $S $S data/20261213_size_test; }
$PY -m worldmodel.planner.cycle run configs/site_server.json $S data/20261213_size_test 12 >> $LOG/test.log 2>&1 &
A=$!
sleep 120
$PY -m worldmodel.planner.size starts configs/size_starts.json configs/site_server.json $S 2 24000 >> $LOG/starts_24000.log 2>&1 &
B=$!
$PY -m worldmodel.planner.size starts configs/size_starts.json configs/site_server.json $S 1 16000 >> $LOG/starts_16000.log 2>&1
wait $B
echo STARTS_BUILT; date -u
wait $A
echo FIRST_BATCH_DONE; date -u
[ -f data/20261213_size_test_large/PLANS.npz ] || { $PY -m worldmodel.planner.size list configs/size_starts.json $S; $PY -m worldmodel.planner.cycle plan configs/size_cycle_large.json $S $S data/20261213_size_test_large; }
$PY -m worldmodel.planner.cycle run configs/site_server.json $S data/20261213_size_test_large 15 >> $LOG/test_large.log 2>&1
echo LARGE_BATCH_DONE; date -u
$PY -m worldmodel.planner.size timing configs/size_timing.json configs/site_server.json $S data/20261213_size_timing one_thread >> $LOG/timing.log 2>&1
date -u
echo FINISHED
