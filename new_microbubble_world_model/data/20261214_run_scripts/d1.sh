#!/bin/bash
# 2026-12-14 调整清单：先重做“开关关着时和改动前逐位相同”（A3、A4 改完以后），再做 D1 的三项检查（粘力 0 + 新算法）。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
DATA=data/20261208_group_16_clumps_2000
STARTS=data/20261212_cycle_extend_starts
LAW=contact_rpyb_adh0
I=/workspace/scratch/rpy_20261214/identity
# 逐位相同：整团阻力、每个粒子各受各的、新算法（rpy_bonded + 接触半径）各一遍，和改动前的那一遍比
$I/identity2.sh turn body each rpyb
/workspace/envs/microbubble/bin/python $I/identity2_compare.py $I old:turn:body old:turn:each ref:turn:rpyb
echo IDENTITY_DONE
# 第 1 项：不出声（6 个压实的起点，一步 0.102 秒；configs/loosen_node.json 的 g0002）
OUT=data/20261214_adjust_silent/$LAW
$PY -m worldmodel.planner.cycle plan configs/loosen_node.json $DATA $STARTS $OUT $LAW
$PY -m worldmodel.planner.cycle run configs/site_server.json $DATA $OUT 6 0:g0002,1:g0002,2:g0002,3:g0002,4:g0002,5:g0002
echo SILENT_DONE
# 第 3 项：生成器试算（种子 0–11，照现在的 configs/generator.json），和第 2 项同时算
( $PY -m worldmodel.datagen.generate batch configs/site_server.json data/20261214_adjust_trial 0 12 6 \
  && $PY -m worldmodel.datagen.generate collect data/20261214_adjust_trial; echo TRIAL_DONE ) > /workspace/scratch/adjust_20261214/d1_trial.log 2>&1 &
# 第 2 项：第 26 节的“声阱的形状”测试（线形 → 点形 → 线形）
OUT=data/20261214_adjust_trap/$LAW
$PY -m worldmodel.planner.trap plan configs/trap_rpy.json configs/site_server.json $DATA data/20261211_follow_test $OUT $LAW
$PY -m worldmodel.planner.trap run configs/site_server.json $DATA $OUT 9
$PY -m worldmodel.planner.pairs measure $DATA $OUT
echo TRAP_DONE
wait
echo D1_DONE
