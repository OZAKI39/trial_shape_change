#!/bin/bash
# README 第 55 节：第一版规划器那一遍里 move_130079_model 的最后一次决策重做（闭环程序加了“任务剩下的步数装不下的动作不参加挑选”以后），
# 然后重做这一遍的汇总和三遍的比较。头一次的记录先另存一份。
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
L=/workspace/scratch/round7_20261222
OUT=data/20261222_closed_loop_two_stage
T=$OUT/tasks/move_130079_model
echo "REDO_START $(date -u +%FT%TZ)"
[ -e $T/RESULT.json ] && { echo "STOP the task already has a result"; exit 1; }
mkdir -p $L/move_130079_model_first_try
cp -p $T/HISTORY.json $T/TIMES.json $T/log.txt $T/steps/choice_17.json $OUT/CLOSED_LOOP.json $OUT/collect.log $L/planners.log $L/move_130079_model_first_try/ || { echo "STOP could not keep the first try"; exit 1; }
rm data/20261222_closed_loop_two_stage/tasks/move_130079_model/steps/choice_17.json
$TORCH -c "
import json
path = 'data/20261222_closed_loop_two_stage/tasks/move_130079_model/TIMES.json'
spent = json.load(open(path))
assert spent[-1]['step'] == 17 and spent[-1]['call'] == 'control'
open(path, 'w').write(json.dumps(spent[:-1], indent=1) + '\n')
" || { echo "STOP the timing record is not as expected"; exit 1; }
$PY -m worldmodel.planner.closed_loop batch configs/site_server.json $OUT/config.json $OUT 1 >> $OUT/batch.log 2>&1
echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
echo "COLLECT exit $? $(date -u +%FT%TZ)"
$TORCH -B -m worldmodel.planner.closed_loop planners configs/closed_loop_expected.json data/20261222_closed_loop_tolerance data/20261222_closed_loop_two_stage data/20261222_closed_loop_search data/20261222_closed_loop_search/PLANNERS.json > $L/planners.log 2>&1
echo "PLANNERS exit $? $(date -u +%FT%TZ)"
echo "REDO_DONE $(date -u +%FT%TZ)"
