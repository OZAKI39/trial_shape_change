#!/bin/bash
# 正式的一批（服务器）：种子 0–511，全部用 configs/generator.json 的默认值（16 个泡一组，大团 64–2000 个泡按对数均匀取）；跑完汇总成 dataset.npz。
# 用法：setsid nohup bash data/20261208_group_16_clumps_2000/run_batch.sh < /dev/null > data/20261208_group_16_clumps_2000/run_batch.log 2>&1 &
ROOT=/workspace/new_microbubble_world_model
HERE=$ROOT/data/20261208_group_16_clumps_2000
PY=/workspace/envs/microbubble/bin/python
export PYTHONPATH=$ROOT:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
cd $ROOT
date "+started %F %T"
$PY -m worldmodel.datagen.generate batch $ROOT/configs/site_server.json $HERE 0 512 15 > $HERE/batch_000000_000512.log 2>&1
date "+batch finished %F %T"
$PY -m worldmodel.datagen.generate collect $HERE > $HERE/collect.log 2>&1
date "+collected %F %T"
date > $HERE/DONE
