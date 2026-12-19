#!/bin/bash
# “控制器的改动清单（第一轮）”改动 2 的试跑：清单里第 0 个起点（种子 1519，第 14 步分叉）先算 1 个 prefix，再同时算它的 14 个候选和
# 1 个“原样”的分叉；汇总样本；用只含这一个起点的清单做判据 1 的核对（fork_test same）和一次打分（fork_test score，只看程序走不走得通）。
# 算出来的 prefix 和分叉就写在正式的文件夹里（$OUT），成批跑时已经有 PREFIX.json、RUN.json 的会跳过。
# 启动：setsid nohup bash data/20261219_run_scripts/fork_trial.sh < /dev/null >> /workspace/scratch/fork_20261219/fork_trial.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
export PYTHONFAULTHANDLER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PY="/workspace/envs/microbubble/bin/python -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
export SITE=configs/site_server.json
export OUT=data/20261219_fork_test
export STATES=$OUT/FORK_STATES.json
export L=/workspace/scratch/fork_20261219
mkdir -p $L/trial
echo TRIAL_START $(date -u)
$PY -m worldmodel.datagen.generate prefix $SITE data/20261218_check_runs_with_512/runs/run_001519 14 $OUT > $L/trial/prefix.log 2>&1
echo PREFIX exit $? $(date -u)
seq 0 14 | xargs -P 15 -I{} bash -c '$PY -m worldmodel.datagen.generate fork $SITE $STATES $OUT 0 {} > $L/trial/fork_{}.log 2>&1; echo FORK {} exit $? $(date -u)'
echo FORKS_DONE $(ls $OUT/runs/*/RUN.json | wc -l) $(date -u)
$PY -m worldmodel.datagen.generate collect $OUT > $L/trial/collect.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 16 > $L/trial/retake.log 2>&1
echo DATASET exit $? $(date -u)
/workspace/envs/microbubble/bin/python -B -c "
import json
made = json.load(open('$STATES'))
made['states'] = made['states'][:1]
json.dump(made, open('$L/trial/states_first.json', 'w'), ensure_ascii=False)"
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.planner.fork_test same configs/fork_test.json $L/trial/states_first.json $OUT $L/trial/FORK_SAME.json > $L/trial/same.log 2>&1
echo SAME exit $? $(date -u)
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.planner.fork_test score configs/fork_test.json $L/trial/states_first.json $OUT $L/trial/score > $L/trial/score.log 2>&1
echo SCORE exit $? $(date -u)
echo TRIAL_DONE $(date -u)
