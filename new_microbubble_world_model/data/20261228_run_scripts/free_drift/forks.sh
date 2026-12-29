#!/bin/bash
# README 第 69 节，补数据第一步：在租的机器上算带坡的分叉。清单是笔记本上 planner/fork_states.py 的 slopes 写的
# （configs/slope_forks.json 的四套起点），放在 data/20261228_free_drift/lists/。
#   large_a、large_b   12 个进训练的 130 微米起点：每个 4 个坡度 × 43 条 + 平放时偏开的 24 条，共 2 352 条 → data/20261228_slope_forks/
#   small              第 48 节的 96 个起点里的 24 个：每个 2 个坡度 × 25 条，共 1 200 条 → 同一个文件夹（起点的存档在这里重算）
#   exam               4 个考试用的起点：5°、10° × 43 条，共 344 条 → data/20261228_slope_forks_exam/（只检验，不进训练）
#   pilot_large、pilot_small   先试的 24 条（large_a 头一个起点的头 16 条、small 头一个起点的头 8 条），量速度用；它们就是正式的
#                      那几条，后面成批跑时跳过
# 大团的分叉照闭环的规矩（规矩 A）打开“组内联立放到显卡上算”的开关：从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，
# 写成 data/20261228_free_drift/site.json；小一些的团照第 48 节用 configs/site_server.json（处理器）。两份配置文件都不改。
# 用法（在本工程根目录）：bash data/20261228_run_scripts/free_drift/forks.sh SET WORKERS
# 启动：setsid nohup bash data/20261228_run_scripts/free_drift/forks.sh large_a 16 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
NOTES=data/20261228_free_drift
[ -e $NOTES/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$NOTES/site.json', 'w'), indent=1)"
SITE=$NOTES/site.json
OUT=data/20261228_slope_forks
case $1 in
    small|pilot_small) SITE=configs/site_server.json ;;
    exam) OUT=data/20261228_slope_forks_exam ;;
esac
mkdir -p $OUT
echo "FORKS_START $1 workers=$2 site=$SITE out=$OUT $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
md5sum worldmodel/datagen/generate.py worldmodel/datagen/designed.py worldmodel/datagen/simulate.py worldmodel/planner/fork_states.py \
    configs/slope_forks.json configs/generator.json configs/site_server.json $NOTES/site.json $NOTES/lists/FORK_STATES_$1.json
$PY -m worldmodel.datagen.generate forks $SITE $NOTES/lists/FORK_STATES_$1.json $OUT $2 >> $OUT/forks_$1.log 2>&1
echo "FORKS_DONE $1 exit $? runs $(ls $OUT/runs/*/RUN.json 2>/dev/null | wc -l) $(date -u +%FT%TZ)"
