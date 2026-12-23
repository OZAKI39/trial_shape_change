#!/bin/bash
# README 第 60 节的闭环（“第十一轮：冻结配置的确认考试”）：五组新目标，每组一份配置（configs/closed_loop_exam_<组名>.json，
# make_configs.py 写的：和 configs/closed_loop_expected.json 只差 tasks、criteria 两节），各跑到 data/20261223_closed_loop_exam/<组名>。
# 模型（models/20261222_unit_tolerance）、18 个候选、控制器都不动；四个起点是 data/20261220_large_test_starts 的四个；hand、model 两种
# 控制器都跑，一共 36 条任务。五组一组接一组地跑，一组里的任务同时做。
# 用法（在本工程根目录）：bash data/20261223_run_scripts/round11/closed_loop_exam.sh WORKERS      WORKERS = 同时做几条任务
# 每一组实际用的配置写在 <组名>/config.json，CLOSED_LOOP.json 里也原样记着。
# 启动：setsid nohup bash data/20261223_run_scripts/round11/closed_loop_exam.sh 12 < /dev/null >> 日志文件 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
EXAM=data/20261223_closed_loop_exam
md5sum worldmodel/planner/closed_loop.py worldmodel/datagen/generate.py configs/closed_loop_expected.json configs/closed_loop_exam_*.json
echo "EXAM_START workers=$1 $(date -u +%FT%TZ)"
for GROUP in back far across rounder move_reshape; do
    OUT=$EXAM/$GROUP
    mkdir -p $OUT
    echo "GROUP_START $GROUP $(date -u +%FT%TZ)"
    [ -e $OUT/config.json ] || cp configs/closed_loop_exam_$GROUP.json $OUT/config.json
    $PY -m worldmodel.planner.closed_loop tasks $OUT/config.json data/20261220_large_test_starts/FORK_STATES.json $OUT
    $PY -m worldmodel.planner.closed_loop batch configs/site_server.json $OUT/config.json $OUT $1 >> $OUT/batch.log 2>&1
    echo "BATCH exit $? finished $(ls $OUT/tasks/*/RESULT.json | wc -l) $(date -u +%FT%TZ)"
    $TORCH -B -m worldmodel.planner.closed_loop collect $OUT/config.json $OUT > $OUT/collect.log 2>&1
    echo "COLLECT exit $? $(date -u +%FT%TZ)"
done
echo "EXAM_DONE $(date -u +%FT%TZ)"
