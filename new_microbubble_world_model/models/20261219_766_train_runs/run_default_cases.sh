#!/bin/bash
# 2026-12-19：用户同意把默认模型换成这个文件夹里 766 条训练运行训的带档次头模型（种子 0；档次的概率、档次范围三个种子合抽，阈值 0.774）。
# 例子动画画它在第 45 节合起来的数据上的测试保持段，先补两样动画要的数，写进这个文件夹（都是新文件，不覆盖已有的）：
#   1. 种子 0 的一步检验（model.check，不带范围：PREDICTIONS.npz、CHECK.json），动画每一步的答案；
#   2. 三个种子每一步以后的连推和抽样连推（hold_paths，带范围：HOLD_PATHS_SCOPE.npz），动画最下面一行；抽样的随机数同 check_holds，
#      所以每份最后一步和这个文件夹里三个种子的 CHECK_HOLDS_SCOPE.npz 的 level_draws 应逐位相同。hold_paths 用和 run_levels.sh 里
#      check_holds 一样的 0–15 号核。
# 两样同时跑。用法（在本工程根目录）：bash models/20261219_766_train_runs/run_default_cases.sh；日志在 models/20261219_766_train_runs/logs/。
PY=/workspace/envs/worldmodel_torch/bin/python
CHECK=data/20261218_check_runs_with_512
DIR=models/20261219_766_train_runs
SEED=$DIR/field_no_plates_shape_levels_seed
LOGS=$DIR/logs
mark() { echo "$1 $(date -u +%FT%TZ)" >> $LOGS/DONE; }
mark "default check start"
(PYTHONPATH=. taskset -c 16-31 $PY -B -m worldmodel.model.check ${SEED}0 $CHECK > $LOGS/default_seed0.check.log 2>&1; mark "default check exit $?") &
(PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.hold_paths $DIR/HOLD_PATHS_SCOPE.npz $CHECK ${SEED}0 ${SEED}1 ${SEED}2 \
    --largest-fraction-min 0.5 > $LOGS/default_hold_paths_scope.log 2>&1; mark "default hold_paths exit $?") &
wait
mark "CASES_DONE"
