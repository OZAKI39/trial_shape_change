#!/bin/bash
# “控制器的改动清单（第一轮）”的成批计算（用户确认以后跑；改动 1 的三项核对和改动 2 的试跑都过了以后才启动）：
#   1. generate forks：清单里 96 个起点的 prefix（第 0 步分叉的 4 个不用），然后 96 × 14 + 24 = 1368 个分叉，看护着同时跑 24 个
#      （试跑时算过的那个起点跳过）；
#   2. collect、retake：分叉的样本汇总到 $OUT；
#   3. fork_test same：判据 1（24 个“原样”的分叉和原来那条运行比）；fork_test score：默认模型三个种子打分、四种挑法、判据 2–4；
#   4. 顺带的小改动：第 46 节比过的两组形状小网络（384 条、766 条训练运行，各三个种子）重跑整段检验（check_holds，现在多存验证段），
#      原来的 CHECK_HOLDS_SCOPE.* 先备份到 $L/side_before，重跑以后核对原有的数组和 JSON 逐位不变（same_check_holds.py）；
#      再跑 compare_holds，写一个新文件（多 validation、both 两项），原来的 COMPARE_HOLDS_runs100_to_200.json 不动。
# 中断以后把这个脚本原样再跑一遍就接着算。prefix 的存档（$OUT/prefix，约 5 GB）留着不删。
# 启动：setsid nohup bash data/20261219_run_scripts/fork_batch.sh < /dev/null >> /workspace/scratch/fork_20261219/fork_batch.log 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
export PYTHONPATH=/workspace/new_microbubble_world_model:/workspace/new_microbubble_aggregation:/workspace/new_microbubble_experiment/experiment/microbubble_tracking
PYBIN=/workspace/envs/microbubble/bin/python
PY="$PYBIN -B -W error::RuntimeWarning"
TORCH=/workspace/envs/worldmodel_torch/bin/python
OUT=data/20261219_fork_test
FIG=figures/20261219_fork_test
L=/workspace/scratch/fork_20261219
mkdir -p $FIG $L/side_before
echo BATCH_START $(date -u)
$PY -m worldmodel.datagen.generate forks configs/site_server.json $OUT/FORK_STATES.json $OUT 24 >> $L/forks.log 2>&1
echo FORKS exit $? finished $(ls $OUT/runs/*/RUN.json | wc -l) errors $(ls $OUT/runs/*/ERROR.txt $OUT/prefix/*/ERROR.txt 2> /dev/null | wc -l) $(date -u)
$PY -m worldmodel.datagen.generate collect $OUT > $L/collect.log 2>&1
$PY -m worldmodel.datagen.generate retake $OUT 24 > $L/retake.log 2>&1
echo DATASET exit $? $(date -u)
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.planner.fork_test same configs/fork_test.json $OUT/FORK_STATES.json $OUT $FIG/FORK_SAME.json > $L/same.log 2>&1
echo SAME exit $? $(date -u)
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.planner.fork_test score configs/fork_test.json $OUT/FORK_STATES.json $OUT $FIG > $L/score.log 2>&1
echo SCORE exit $? $(date -u)

CURVE=models/20261218_held_steps/learning_curve
CHECK=data/20261218_check_runs_with_512
for NAME in runs100_seed0 runs100_seed1 runs100_seed2 runs200_seed0 runs200_seed1 runs200_seed2; do
  D=$CURVE/field_no_plates_shape_net_$NAME
  mkdir -p $L/side_before/$NAME
  [ -e $L/side_before/$NAME/CHECK_HOLDS_SCOPE.npz ] || cp -p $D/CHECK_HOLDS_SCOPE.json $D/CHECK_HOLDS_SCOPE.npz $L/side_before/$NAME/
  PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.model.check_holds $D $CHECK --largest-fraction-min 0.5 > $L/side_check_holds_$NAME.log 2>&1
  echo SIDE_CHECK_HOLDS $NAME exit $? $(date -u)
done
PYTHONPATH=. $TORCH -B data/20261219_run_scripts/same_check_holds.py $L/side_before $CURVE > $L/side_same.txt 2>&1
echo SIDE_SAME exit $? $(date -u)
PYTHONPATH=. taskset -c 0-15 $TORCH -B -m worldmodel.model.compare_holds $CURVE/COMPARE_HOLDS_runs100_to_200_with_validation.json \
    --old $CURVE/field_no_plates_shape_net_runs100_seed0 $CURVE/field_no_plates_shape_net_runs100_seed1 $CURVE/field_no_plates_shape_net_runs100_seed2 \
    --new $CURVE/field_no_plates_shape_net_runs200_seed0 $CURVE/field_no_plates_shape_net_runs200_seed1 $CURVE/field_no_plates_shape_net_runs200_seed2 \
    > $L/side_compare_holds.log 2>&1
echo SIDE_COMPARE exit $? $(date -u)
echo BATCH_DONE $(date -u)
