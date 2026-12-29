#!/bin/bash
# README 第 70 节，补数据：在租的机器上算带推力的分叉。清单是笔记本上 planner/fork_states.py 的 slopes 照
# data/20261229_thrust_forks/combos/COMBOS.json（planner/thrust.py 的 combos：每个起点的各个组合——推力比、方向、减慢倍数）写的，
# 放在 data/20261229_thrust_forks/lists/。
#   large_a、large_b   12 个进训练的 130 微米起点（粗颗粒的存档，289 个粒子）：每个 5 个组合 × 43 条，共 2 580 条 → data/20261229_thrust_forks/
#   small              第 48 节的 96 个起点里的 24 个：每个 2 个组合 × 25 条，共 1 200 条 → 同一个文件夹（起点的存档在这里重算）
#   exam               4 个考试用的起点：5 个组合 × 43 条，共 860 条 → data/20261229_thrust_forks_exam/（只检验，不进训练）
#   pilot_low、pilot_high   量速度用的头 16 条：推力小的一个组合、推力大而减慢少的一个组合（planner/fork_states.py 的 first 从 large_a
#                      的清单里取的）；它们就是正式的那几条，后面成批跑时跳过
# 大团的分叉照闭环的规矩（规矩 A）打开“组内联立放到显卡上算”的开关：从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，
# 写成 data/20261229_thrust_forks/site.json；小一些的团用 configs/site_server.json（处理器）。两份配置文件都不改。
# 用法（在本工程根目录）：bash data/20261229_run_scripts/thrust/forks.sh SET WORKERS
# 启动：setsid nohup bash data/20261229_run_scripts/thrust/forks.sh large_a 16 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
NOTES=data/20261229_thrust_forks
[ -e $NOTES/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$NOTES/site.json', 'w'), indent=1)"
SITE=$NOTES/site.json
OUT=data/20261229_thrust_forks
case $1 in
    small) SITE=configs/site_server.json ;;
    exam) OUT=data/20261229_thrust_forks_exam ;;
esac
mkdir -p $OUT
echo "FORKS_START $1 workers=$2 site=$SITE out=$OUT $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
md5sum worldmodel/datagen/generate.py worldmodel/datagen/designed.py worldmodel/datagen/simulate.py worldmodel/planner/fork_states.py \
    configs/slope_forks.json configs/generator.json configs/site_server.json $NOTES/site.json $NOTES/lists/$1.json
$PY -m worldmodel.datagen.generate forks $SITE $NOTES/lists/$1.json $OUT $2 >> $OUT/forks_$1.log 2>&1
echo "FORKS_DONE $1 exit $? runs $(ls $OUT/runs/*/RUN.json 2>/dev/null | wc -l) $(date -u +%FT%TZ)"
