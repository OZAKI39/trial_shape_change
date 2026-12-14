#!/bin/bash
# 2026-12-14 第三轮（大批生成前的改动清单）第 3 步：改完改动 1、2、3b、5 以后用种子 0–47 重跑 48 条，每条 30 步
# （configs/generator.json 现在的设置）。一共 15 个进程同时算。粒子最多的五条（种子 41、28、38、4、6）各占一个进程、一开始就算，
# 免得排在后面拖长总用时；其余分成互不重叠的几段种子。batch 开头只清自己这一段里没算完的运行，所以几段不能重叠。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261214_round3_batch
L=/workspace/scratch/round3_20261214
G="$PY -m worldmodel.datagen.generate batch configs/site_server.json $OUT"
$G 41 42 1 > $L/batch_41.log 2>&1 &
$G 28 29 1 > $L/batch_28.log 2>&1 &
$G 38 39 1 > $L/batch_38.log 2>&1 &
$G 4 5 1 > $L/batch_04.log 2>&1 &
$G 6 7 1 > $L/batch_06.log 2>&1 &
( $G 0 4 7; $G 5 6 7; $G 7 28 7; echo POOL_A_DONE ) > $L/batch_a.log 2>&1 &
( $G 29 38 3; $G 39 41 3; $G 42 48 3; echo POOL_B_DONE ) > $L/batch_b.log 2>&1 &
wait
echo RUNS_DONE $(date)
$PY -m worldmodel.datagen.generate collect $OUT
echo COLLECT_DONE
$PY -m worldmodel.datagen.generate retake $OUT 15
echo BATCH_DONE $(date)
