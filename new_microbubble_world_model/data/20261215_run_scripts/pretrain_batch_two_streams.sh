#!/bin/bash
# 2026-12-15 正式的一批预训练数据，在另租的一台机器上接着算（第一台服务器算到 53 条时断了，见 pretrain_record.json）。
# 设置：configs/generator.json 现在的样子（按“加快预训练数据生成的改动清单（12-15）”改过，见 pretrain_record.json 的
# two_settings），种子 48–511，每条 30 步，每条运行一个进程（generate batch SEED SEED+1 1）、一份日志。
# 已经有 RUN.json 的运行不再算（前 53 条是原样带过来的）。
# 这台机器有 8 个快核（CPU 0–15，每个核两个线程）和 16 个慢核（CPU 16–31），一条运行只用一个核，所以分两路同时算：
#   快核一路：按启动顺序（泡从多到少，pretrain_order.py）从头往后取，同时算 8 条；
#   慢核一路：同一张顺序表从尾往前取，同时算 16 条。
# 每一路取一条运行之前先建 claims/种子 这个空文件夹，建成了才算；同一个名字只能建成一次，所以一条运行不会被两路各算一遍。
# 中断以后把这个脚本原样再跑一遍就接着算：开头会把上一次留下的 claims 清掉；没算完的运行从它存下的最后一步接着算
# （每走完一步存一次档，generate.py 的 resume.pkl；接了几次记在 RUN.json 的 simulation.resumes）。
# 每一步最多算 4 小时（configs/generator.json 的 simulation.budget_s），这里不改；碰到了，这条运行按 PRETRAIN_WALL_BUDGET 停下。
# 算完以后 collect、retake。
# 启动（断开登录不会停）：
#   mkdir -p /workspace/scratch/pretrain_20261215
#   setsid nohup bash data/20261215_run_scripts/pretrain_batch_two_streams.sh < /dev/null >> /workspace/scratch/pretrain_20261215/pretrain_batch.log 2>&1 &
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261215_pretrain_512
export L=/workspace/scratch/pretrain_20261215
mkdir -p $OUT/runs $L/runs $L/claims
echo BATCH_START $(date -u)
cp data/20261215_run_scripts/pretrain_record.json $OUT/BATCH_RECORD.json
echo FINISHED_BEFORE $(ls $OUT/runs/*/RUN.json | wc -l)
[ -s $L/order.txt ] || $PY data/20261215_run_scripts/pretrain_order.py configs/site_server.json 48 512 > $L/order.txt
echo ORDERED $(wc -l < $L/order.txt)
rmdir $L/claims/* 2> /dev/null
one() {
  [ -e $OUT/runs/$(printf "run_%06d" $1)/RUN.json ] && return 0
  mkdir $L/claims/$1 2> /dev/null || return 0
  $PY -m worldmodel.datagen.generate batch configs/site_server.json $OUT $1 $(($1 + 1)) 1 >> $L/runs/run_$1.log 2>&1
}
export -f one
cut -d' ' -f1 $L/order.txt | taskset -c 0-15 xargs -P 8 -I{} bash -c 'one {}' &
tac $L/order.txt | cut -d' ' -f1 | taskset -c 16-31 xargs -P 16 -I{} bash -c 'one {}' &
wait
echo RUNS_DONE $(date -u)
$PY -m worldmodel.datagen.generate collect $OUT
echo COLLECT_DONE $(date -u)
$PY -m worldmodel.datagen.generate retake $OUT 24
echo BATCH_DONE $(date -u)
