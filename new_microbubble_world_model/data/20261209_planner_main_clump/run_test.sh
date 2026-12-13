#!/bin/bash
# 规划程序接到"主要的团 + 近邻"的模型上，重做第一次测试（同样的 123 个案例；README 第 17 节）。
# 在工程根目录运行：bash data/20261209_planner_main_clump/run_test.sh STEP   （STEP：plan、execute、judge、together 依次各跑一次）
#   plan     六个模型（带"会不会混进来"出口的 3 次训练、没有出口的 3 次训练）各给每个案例挑旋钮；三个同时挑，每个用 4 个 CPU 线程
#   execute  仿真器只算规划程序挑的那一组（原来的旋钮、随便抽的旋钮和第一次测试是同一批，用第一次测试算过的结果）；同时算 5 个
#   judge    仿真器算出来的结果和目标比；第一次测试的结果按"只看主要的团"的比法重比一遍，写在 first_test/（原来的文件夹不动）
#   together 不再算仿真的核对：同一种模型的 3 次训练各给已经算过仿真的几组旋钮打一遍分（TOGETHER_*.npz）
set -e
cd /home/lzy/projects/new_microbubble_world_model
OUT=data/20261209_planner_main_clump
DATA=data/20261208_group_16_clumps_2000
SIM=/home/lzy/projects/new_microbubble_aggregation
TORCH_PY=/home/lzy/projects/new_microbubble_experiment/experiment/.venv_baseline312/bin/python
PY=$SIM/.venv/bin/python
MIX="models/20261209_mix_in/mix_in_seed0 models/20261209_mix_in/mix_in_seed1 models/20261209_mix_in/mix_in_seed2"
PLAIN="models/20261209_main_clump/main_clump_seed0 models/20261209_main_clump/main_clump_seed1 models/20261209_main_clump/main_clump_seed2"

if [ "$1" = plan ]; then
    for set in "$MIX" "$PLAIN"; do
        for model in $set; do
            PYTHONPATH=.:$SIM $TORCH_PY -B -m worldmodel.planner.plan configs/planner.json configs/site_laptop.json $model $DATA $OUT/$(basename $model) \
                > $OUT/plan_$(basename $model).log 2>&1 &
        done
        wait
    done
    tail -n 1 $OUT/plan_*.log
fi

if [ "$1" = execute ]; then
    for model in $MIX $PLAIN; do
        PYTHONPATH=.:$SIM:/home/lzy/projects/new_microbubble_experiment/experiment/microbubble_tracking $PY -B -m worldmodel.planner.execute \
            configs/site_laptop.json $DATA $OUT/$(basename $model) 5 planner > $OUT/execute_$(basename $model).log 2>&1
        tail -n 1 $OUT/execute_$(basename $model).log
    done
fi

if [ "$1" = judge ]; then
    for model in $MIX $PLAIN; do
        PYTHONPATH=.:$SIM $TORCH_PY -B -m worldmodel.planner.judge $model $DATA $OUT/$(basename $model) > $OUT/judge_$(basename $model).log 2>&1
    done
    PYTHONPATH=.:$SIM $TORCH_PY -B -m worldmodel.planner.judge models/20261208_variants/practice80k_move_term_seed0 $DATA \
        data/20261209_planner_first_test $OUT/first_test > $OUT/judge_first_test.log 2>&1
    tail -n 6 $OUT/judge_*.log
fi

if [ "$1" = together ]; then
    PYTHONPATH=.:$SIM $TORCH_PY -B -m worldmodel.planner.together configs/planner.json $DATA data/20261209_planner_first_test $OUT \
        $OUT/TOGETHER_main_clump.npz $PLAIN > $OUT/together_main_clump.log 2>&1
    PYTHONPATH=.:$SIM $TORCH_PY -B -m worldmodel.planner.together configs/planner.json $DATA data/20261209_planner_first_test $OUT \
        $OUT/TOGETHER_mix_in.npz $MIX > $OUT/together_mix_in.log 2>&1
    tail -n 3 $OUT/together_*.log
fi
