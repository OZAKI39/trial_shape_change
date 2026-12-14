#!/bin/bash
# 2026-12-14 第二轮：改完以后的头一组核对。① 开关不写时和改动前逐位相同（四种算法）；② 通道壁的修正不走时间步的三项核对；
# ③ 生成器试跑两条小的运行（上一批里因为粒子到尽头停下的种子 11、5）。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
W=/workspace/scratch/round2_20261214
$W/identity/identity3.sh after body each rpyb rpybt
/workspace/envs/microbubble/bin/python $W/identity/identity3_compare.py $W/identity body each rpyb rpybt
echo IDENTITY_COMPARED
$PY -m worldmodel.planner.flow wall configs/flow_test.json configs/site_server.json data/20261214_round2_wall_static
echo STATIC_DONE
for seed in 11 5; do
  $PY -m worldmodel.datagen.generate run configs/site_server.json $W/smoke $seed > $W/smoke_$seed.log 2>&1
  tail -n 3 $W/smoke_$seed.log
done
echo CHECKS1_DONE
