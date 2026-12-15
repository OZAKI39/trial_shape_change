#!/bin/bash
# “加快预训练数据生成的改动清单（12-15）”改动 2 的对照：一条小运行算两遍，一遍不打断，一遍中途杀掉两次再接着算，
# 两遍的样本、旋钮、粒子位置应该逐个数相同。
# 用法（在新机器上）：bash data/20261215_run_scripts/accel_resume.sh SEED KILL_STEP_1 KILL_STEP_2
#   SEED：种子；KILL_STEP_1、KILL_STEP_2：在算第几步（从 0 数）的时候杀掉（挑一个设计段中间的步、一个随机步）。
# 结果在 data/20261215_accel_checks/resume/：whole/（不打断）、cut/（杀掉两次）、RESUME.json（比的结果）。
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
SEED=$1
OUT=data/20261215_accel_checks/resume
L=/workspace/scratch/accel_20261215/resume
RUN=$OUT/cut/runs/$(printf "run_%06d" $SEED)
ONE="taskset -c 0-7 $PY -m worldmodel.datagen.generate batch configs/site_server.json"
mkdir -p $L
echo WHOLE_START $(date -u +%T)
$ONE $OUT/whole $SEED $((SEED + 1)) 1 > $L/whole.log 2>&1
echo WHOLE_DONE $(date -u +%T)
for stop in $2 $3; do
  setsid $ONE $OUT/cut $SEED $((SEED + 1)) 1 >> $L/cut.log 2>&1 &
  pid=$!
  # 等上一步的存档写完（这时第 stop 步已经开始算），再等 1 秒，把这一组进程（成批跑的外壳和它的子进程）一起杀掉
  until [ -e $RUN/resume_frames/step_$(printf "%02d" $((stop - 1))).npz ]; do sleep 0.2; done
  sleep 1
  kill -9 -- -$pid
  sleep 1
  echo KILLED_IN_STEP $stop $(date -u +%T) steps_in_checkpoint=$(ls $RUN/resume_frames | grep -c "npz$") outputs_of_cut_step=$(ls $RUN/parts | grep -c "step_$(printf "%02d" $stop)")
done
$ONE $OUT/cut $SEED $((SEED + 1)) 1 >> $L/cut.log 2>&1
echo CUT_DONE $(date -u +%T)
$PY data/20261215_run_scripts/accel_resume_compare.py $OUT/whole/runs/$(printf "run_%06d" $SEED) $RUN $2 $3 $OUT/RESUME.json
