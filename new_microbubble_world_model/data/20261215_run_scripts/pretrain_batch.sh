#!/bin/bash
# 2026-12-15 正式的一批预训练数据：configs/generator.json 现在的设置（不改），种子 0–511，每条 30 步，在服务器上算。
# 种子 0–47 已经在 data/20261214_round3_batch 里算过（设置相同），把那 48 个运行文件夹原样拷过来，不重算；
# 种子 48–511 按起始状态里泡的总数从多到少启动（pretrain_order.py），同时算 15 条，每条运行一个进程
# （generate batch SEED SEED+1 1），每条运行一份日志。已经有 RUN.json 的运行会跳过，所以中断以后把这个脚本原样再跑一遍就接着算。
# 算完以后 collect、retake。所用程序的提交号和这一批的说明在 pretrain_record.json，拷进这一批的文件夹（BATCH_RECORD.json）。
# 启动（断开登录不会停）：
#   mkdir -p /workspace/scratch/pretrain_20261215
#   setsid nohup bash data/20261215_run_scripts/pretrain_batch.sh < /dev/null >> /workspace/scratch/pretrain_20261215/pretrain_batch.log 2>&1 &
cd /workspace/new_microbubble_world_model
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
export OUT=data/20261215_pretrain_512
export L=/workspace/scratch/pretrain_20261215
REUSED=data/20261214_round3_batch
mkdir -p $OUT/runs $L/runs
echo BATCH_START $(date -u)
cp data/20261215_run_scripts/pretrain_record.json $OUT/BATCH_RECORD.json
for seed in $(seq 0 47); do
  name=$(printf "run_%06d" $seed)
  [ -e $OUT/runs/$name ] || cp -a $REUSED/runs/$name $OUT/runs/$name
done
echo REUSED_RUNS $(ls $OUT/runs | wc -l)
[ -s $L/order.txt ] || $PY data/20261215_run_scripts/pretrain_order.py configs/site_server.json 48 512 > $L/order.txt
echo ORDERED $(wc -l < $L/order.txt)
cut -d' ' -f1 $L/order.txt | xargs -P 15 -I{} bash -c '$PY -m worldmodel.datagen.generate batch configs/site_server.json $OUT {} $(({} + 1)) 1 >> $L/runs/run_{}.log 2>&1'
echo RUNS_DONE $(date -u)
$PY -m worldmodel.datagen.generate collect $OUT
echo COLLECT_DONE $(date -u)
$PY -m worldmodel.datagen.generate retake $OUT 15
echo BATCH_DONE $(date -u)
