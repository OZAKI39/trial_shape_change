#!/bin/bash
# 8、16、32 个泡一组的对比（服务器）：同样的 128 个种子各跑一批，快的先跑；每批跑完汇总成 dataset.npz。
# 用法：setsid nohup bash data/20261208_group_size/run_comparison.sh < /dev/null > data/20261208_group_size/run_comparison.log 2>&1 &
ROOT=/workspace/new_microbubble_world_model
HERE=$ROOT/data/20261208_group_size
PY=/workspace/envs/microbubble/bin/python
export PYTHONPATH=$ROOT:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
cd $ROOT
for g in 32 16 08; do
  mkdir -p $HERE/group_$g
  $PY -m worldmodel.datagen.generate batch $ROOT/configs/site_server.json $HERE/group_$g 0 128 15 $HERE/group_$g.json > $HERE/group_$g/batch_000000_000128.log 2>&1
  $PY -m worldmodel.datagen.generate collect $HERE/group_$g > $HERE/group_$g/collect.log 2>&1
  date "+group_$g finished %F %T"
done
date > $HERE/DONE
