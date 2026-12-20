#!/bin/bash
# “改动清单（第二轮）”改动 3 的训练和整段检验（用户 12-20 同意以后跑）。VERSION 是 models/20261219_fork_trained/configs 里的一个版本名：
#   more_data（V1，补分叉数据）、more_data_extent_field（V2，补数据并按团的实际范围量声场）、all_forks / all_forks_extent_field（最后用的模型）。
# 每个版本三个种子，种子 K 配模型 B 种子 K（models/20261215_field/field_no_plates_seedK），一个接一个：
#   1. 形状小网络（shape_net）：训练数据 $TRAIN = 766 条训练运行和上一轮的分叉汇总在一起的样本，哪些分叉进训练写在版本的配置里；
#   2. 档次头（level_head）：设置同第 44、47 节（models/20261218_shape_levels/configs/level_head_seedK.json）；
#   3. 整段检验（check_holds --largest-fraction-min 0.5）：第 45 节合起来的样本（$CHECK），测试段和验证段，每段抽样连推 100 份；
# 然后三个种子合抽、在验证段上重定档次范围的阈值（check_levels），再和现在的默认模型成对比较（compare_holds；旧的一组用
# 766 条训练运行的三个形状小网络的检验结果，它们连推一次的数和默认模型逐位相同，文件里带验证段）。
# 用法（在本工程根目录）：bash data/20261219_run_scripts/round2/train_versions.sh VERSION CORES    例：… more_data 0-7
cd /workspace/new_microbubble_world_model || exit 1
PY=/workspace/envs/worldmodel_torch/bin/python
TRAIN=data/20261219_train_runs_with_forks
CHECK=data/20261218_check_runs_with_512
OLD=models/20261218_held_steps/learning_curve/field_no_plates_shape_net_runs200_seed
VERSION=$1
CORES=$2
HERE=models/20261219_fork_trained/$VERSION
mkdir -p $HERE/logs
mark() { echo "$VERSION $1 $(date -u +%FT%TZ)" >> models/20261219_fork_trained/DONE; }
for K in 0 1 2; do
    NET=$HERE/field_no_plates_shape_net_seed$K
    HEAD=$HERE/field_no_plates_shape_levels_seed$K
    mark "seed $K start"
    [ -e $NET/shape_net.pt ] || PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.shape_net models/20261219_fork_trained/configs/shape_net_${VERSION}_seed$K.json \
        $TRAIN models/20261215_field/field_no_plates_seed$K $NET > $HERE/logs/shape_net_seed$K.train.log 2>&1
    mark "seed $K shape_net exit $?"
    [ -e $HEAD/level_head.pt ] || PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.level_head models/20261218_shape_levels/configs/level_head_seed$K.json \
        $TRAIN $NET $HEAD > $HERE/logs/shape_levels_seed$K.train.log 2>&1
    mark "seed $K level_head exit $?"
    [ -e $HEAD/CHECK_HOLDS_SCOPE.npz ] || PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_holds $HEAD $CHECK --largest-fraction-min 0.5 \
        > $HERE/logs/shape_levels_seed$K.check_holds_scope.log 2>&1
    mark "seed $K check_holds exit $?"
done
S=$HERE/field_no_plates_shape_levels_seed
PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_levels $HERE ${S}0 ${S}1 ${S}2 --largest-fraction-min 0.5 > $HERE/logs/check_levels_scope.log 2>&1
mark "check_levels exit $?"
PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.compare_holds $HERE/COMPARE_HOLDS_with_default.json --old ${OLD}0 ${OLD}1 ${OLD}2 \
    --new ${S}0 ${S}1 ${S}2 > $HERE/logs/compare_holds.log 2>&1
mark "compare_holds exit $?"
mark "VERSION_DONE"
