#!/bin/bash
# README 第 62 节，改动点 1、2：在 8 个进训练的大团起点上收闭环数据。每个起点 20 个随机目标 × 三种控制器（手工规则、模型、探索控制器）
# = 480 条搬运任务，配置是 configs/closed_loop_off_centre.json（目标是 make_config.py 抽好写在里面的）。
# 规矩 A：这一轮的闭环一律打开“组内联立放到显卡上算”的开关。开关写在站点设置里：这里从 configs/site_server.json 抄一份、加上
# "group_solve": "gpu"，写成结果文件夹里的 site.json；configs/site_server.json 和 configs/generator.json 不改。
# 结果写在 data/20261225_closed_loop_off_centre（新文件夹）：site.json、config.json（配置的一份拷贝）、TASKS.json、PILOT.json（先试跑的
# 24 条的名字：每个起点的第 0 个目标 × 三种控制器）、tasks/<任务名>/。
# 用法（在本工程根目录）：bash data/20261225_run_scripts/round12/collect_data.sh WORKERS pilot|rest
#   WORKERS = 同时做几条任务；pilot = 只做 PILOT.json 的 24 条，rest = 把剩下的做完（先 pilot，check_pilot.py 五项都对了再 rest）。
# 启动：setsid nohup bash data/20261225_run_scripts/round12/collect_data.sh 12 pilot < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
OUT=data/20261225_closed_loop_off_centre
STARTS=data/20261220_large_train_starts/FORK_STATES.json
mkdir -p $OUT
[ -e $OUT/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$OUT/site.json', 'w'), indent=1)"
[ -e $OUT/config.json ] || cp configs/closed_loop_off_centre.json $OUT/config.json
md5sum worldmodel/planner/closed_loop.py worldmodel/datagen/generate.py worldmodel/datagen/simulate.py configs/closed_loop_off_centre.json $OUT/config.json \
    configs/site_server.json configs/generator.json $OUT/site.json /workspace/new_microbubble_aggregation/microbubble/bubble_response.py \
    /workspace/new_microbubble_aggregation/microbubble/gpu.py /workspace/new_microbubble_aggregation/microbubble/_warp_groups.py
echo "STAGE_START $2 workers=$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
$PY -m worldmodel.planner.closed_loop tasks $OUT/config.json $STARTS $OUT
[ -e $OUT/PILOT.json ] || $PY -c "
import json
names = json.load(open('$OUT/TASKS.json'))
json.dump([name for name in names if name.split('_')[2] == '00'], open('$OUT/PILOT.json', 'w'), indent=1)"
if [ "$2" = pilot ]; then
    $PY -m worldmodel.planner.closed_loop batch $OUT/site.json $OUT/config.json $OUT $1 $OUT/PILOT.json >> $OUT/batch_pilot.log 2>&1
else
    $PY -m worldmodel.planner.closed_loop batch $OUT/site.json $OUT/config.json $OUT $1 >> $OUT/batch_rest.log 2>&1
fi
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
echo "STAGE_DONE $2 $(date -u +%FT%TZ)"
