#!/bin/bash
# 2026-12-19（用户同意“重训档次头并做抽样连推检验”）：766 条训练运行训的三个形状小网络（README 第 46 节，
# models/20261218_held_steps/learning_curve/field_no_plates_shape_net_runs200_seed<k>）后面重训档次头，做带抽样的整段检验，
# 在验证段上重定档次范围，再和现在的默认模型在同一批段上成对比较。默认模型、交给控制器的阈值都不换（换不换由用户定）。
#   1. 档次头：设置同第 44 节（models/20261218_shape_levels/configs/level_head_seed<k>.json，和 configs/level_head.json 只差随机种子），
#      种子 k 的头接种子 k 的小网络；样本、训练 / 验证的分法同这个小网络（data/20261218_train_runs_with_512，训练运行 766 条）。
#   2. 整段检验（check_holds --largest-fraction-min 0.5）：第 45 节合起来的样本（data/20261218_check_runs_with_512），
#      169 个测试段、131 个验证段，每段抽样连推 100 份（随机数种子：测试段 100 + k，验证段 200 + k）。
#   3. 合抽（check_levels）：三个种子合起来，在验证段上重定 90 % 档次范围的阈值，测试段上报覆盖和范围几档。
#   4. 成对比较（compare_holds）：旧 = 现在的默认模型在同一份样本上的检验结果（第 45 节，models/20261218_check_runs），
#      新 = 这里的三个；两组都带档次头，所以另比合抽的档次概率（两组的阈值都在同样的验证段上定）。
# 判据（跑之前定好）：
#   一（核对）：不抽样时，这里三个模型的整段检验和 766 条的三个小网络逐位相同（档次头不改连推）。
#   二：合抽的五档对数损失、“至少变长”的 Brier 分数减基础概率，95 % 范围整个在 0 以下（同第 44 节）。
#   三：重定的 90 % 档次范围在测试段上的覆盖不低于 80 %（同第 44 节）。
#   建议换默认模型的条件：一至三都过，而且合抽的对数损失、Brier 分数和现在的默认模型成对比（新 − 旧），95 % 范围都不整个在 0 以上。
# 启动（在本工程根目录，租的机器上；断开登录不会停）：
#   setsid nohup bash models/20261219_766_train_runs/run_levels.sh < /dev/null > models/20261219_766_train_runs/logs/run_levels.out 2>&1 &
cd /workspace/new_microbubble_world_model || exit 1
PY=/workspace/envs/worldmodel_torch/bin/python
TRAIN=data/20261218_train_runs_with_512
CHECK=data/20261218_check_runs_with_512
SHAPE=models/20261218_held_steps/learning_curve/field_no_plates_shape_net_runs200_seed
OLD=models/20261218_check_runs/field_no_plates_shape_levels_seed
HERE=models/20261219_766_train_runs
NAME=field_no_plates_shape_levels_seed
mkdir -p $HERE/logs
for K in 0 1 2; do
    echo "$NAME$K start $(date -u +%FT%TZ)" >> $HERE/logs/DONE
    PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.level_head models/20261218_shape_levels/configs/level_head_seed$K.json $TRAIN $SHAPE$K \
        $HERE/$NAME$K > $HERE/logs/$NAME$K.train.log 2>&1 \
    && PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.check_holds $HERE/$NAME$K $CHECK --largest-fraction-min 0.5 \
        > $HERE/logs/$NAME$K.check_holds_scope.log 2>&1
    echo "$NAME$K exit $? $(date -u +%FT%TZ)" >> $HERE/logs/DONE
done
PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.check_levels $HERE $HERE/${NAME}0 $HERE/${NAME}1 $HERE/${NAME}2 --largest-fraction-min 0.5 \
    > $HERE/logs/check_levels_scope.log 2>&1
echo "check_levels exit $? $(date -u +%FT%TZ)" >> $HERE/logs/DONE
PYTHONPATH=. taskset -c 0-15 $PY -B -m worldmodel.model.compare_holds $HERE/COMPARE_HOLDS.json --old ${OLD}0 ${OLD}1 ${OLD}2 \
    --new $HERE/${NAME}0 $HERE/${NAME}1 $HERE/${NAME}2 > $HERE/logs/compare_holds.log 2>&1
echo "compare_holds exit $? $(date -u +%FT%TZ)" >> $HERE/logs/DONE
echo "ALL_DONE $(date -u +%FT%TZ)" >> $HERE/logs/DONE
