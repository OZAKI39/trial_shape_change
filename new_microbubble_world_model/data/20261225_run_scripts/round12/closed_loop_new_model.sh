#!/bin/bash
# README 第 62 节，改动点 3 的后一半（过关线 12-4、只报告的 12-3）：新模型用显卡开关重跑 26 条模型任务 —— configs/closed_loop_expected.json
# 的 8 条（4 个没见过的 130 微米起点 × 变形、搬运），加第 60 节确认考试五组的 18 条。
# 每一组实际用的配置写在结果文件夹的 config.json：原来那份配置只改两项 —— model_dirs 换成新模型的三份；controllers 只留 model
# （手工规则不读模型，它的成绩不随模型变，这一遍不重跑）。原来的配置文件都不改。
# 规矩 A：站点设置从 configs/site_server.json 抄一份、加上 "group_solve": "gpu"，写成结果文件夹里的 site.json。
# 结果写在 data/20261225_closed_loop_off_centre_model/<组名>（expected、back、far、across、rounder、move_reshape；新文件夹）。
# 六组一组接一组地跑，一组里的任务同时做。跑完按第 59 节的方法给新模型重标误差范围（configs/error_range_off_centre.json，写
# <新模型的文件夹>/ERROR_RANGE.json），再数默认模型原来的范围盖住这 26 条里的多少（只打印）。
# 用法（在本工程根目录）：bash data/20261225_run_scripts/round12/closed_loop_new_model.sh WORKERS      WORKERS = 同时做几条任务
# 启动：setsid nohup bash data/20261225_run_scripts/round12/closed_loop_new_model.sh 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
MODEL=models/20261225_unit_off_centre
ALL=data/20261225_closed_loop_off_centre_model
mkdir -p $ALL
[ -e $ALL/site.json ] || $PY -c "
import json
site = json.load(open('configs/site_server.json'))
site['group_solve'] = 'gpu'
json.dump(site, open('$ALL/site.json', 'w'), indent=1)"
md5sum worldmodel/planner/closed_loop.py worldmodel/datagen/generate.py worldmodel/datagen/simulate.py configs/closed_loop_expected.json \
    configs/closed_loop_exam_*.json configs/site_server.json $ALL/site.json $MODEL/seed*/combined/*.pt
echo "NEW_MODEL_LOOPS_START workers=$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
LOOPS=""
for GROUP in expected back far across rounder move_reshape; do
    OUT=$ALL/$GROUP
    SOURCE=configs/closed_loop_exam_$GROUP.json
    [ $GROUP = expected ] && SOURCE=configs/closed_loop_expected.json
    mkdir -p $OUT
    echo "GROUP_START $GROUP $(date -u +%FT%TZ)"
    [ -e $OUT/config.json ] || $TORCH -c "
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg['model_dirs'] = [f'{sys.argv[2]}/seed{k}/combined' for k in range(3)]
cfg['controllers'] = ['model']
open(sys.argv[3] + '/config.json', 'w').write(json.dumps(cfg, indent=1, ensure_ascii=False) + '\n')
" $SOURCE $MODEL $OUT
    $PY -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
    $PY -m worldmodel.planner.closed_loop batch $ALL/site.json $OUT/config.json $OUT $1 >> $OUT/batch.log 2>&1
    echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
    $TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
    echo "COLLECT exit $? $(date -u +%FT%TZ)"
    LOOPS="$LOOPS $OUT"
done
$TORCH -B -m worldmodel.planner.error_range calibrate configs/error_range_off_centre.json > $ALL/error_range_calibrate.log 2>&1
echo "ERROR_RANGE exit $? $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.error_range inside models/20261222_unit_tolerance/ERROR_RANGE.json $LOOPS > $ALL/inside_default_range.json 2> $ALL/inside_default_range.log
echo "INSIDE_DEFAULT_RANGE exit $? $(date -u +%FT%TZ)"
echo "NEW_MODEL_LOOPS_DONE $(date -u +%FT%TZ)"
