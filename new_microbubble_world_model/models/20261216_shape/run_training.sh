#!/bin/bash
# 2026-12-16 “让同一个模型学会形状变化”这一轮的训练：以模型 B（configs/model_field_no_plates.json）为底逐档叠加，
# 同一批数据 data/20261215_pretrain_512（不重新生成，存好的声场文件沿用）。
#   shape_loss_seed0      S1  + 训练误差里把形状四项放大          configs/model_field_shape_loss.json
#   shape_rollout_seed0   S2  + 训练时连着往后推 4 步              configs/model_field_shape_rollout.json
#   shape_history_seed0   S3  + 形状历史往回看 1 步                configs/model_field_shape_history.json
# 每个模型：训练 → 在测试运行上检验（check）→ 按样本里存下的标记分组（check_by_tag）→ 保持段整段往后推（check_holds）。
# 在另租的机器上跑；用法（在工程根目录）：bash models/20261216_shape/run_training.sh 用哪几个核 名字 [名字 …]
# 写到别的文件夹（要有 configs/名字.json 和 logs/）：前面加 OUT=那个文件夹。models/20261216_shape_weight1 = 同样三档、
# 形状四项的 weight 从 2 降到 1 重训的（清单的“判据二”：位置或方向退步时这样做）。
# 同一次调用里的几个模型一个接一个；要同时跑就分几次调用，各用各的核（8 个快核是 0-15 号，16 个慢核是 16-31 号）。
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
OUT=${OUT:-models/20261216_shape}
CORES=$1
shift
for NAME in "$@"; do
    echo "$NAME start $(date -u +%FT%TZ) cores $CORES" >> $OUT/logs/DONE
    PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.train $OUT/configs/$NAME.json $DATA $OUT/$NAME > $OUT/logs/$NAME.train.log 2>&1 \
    && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check $OUT/$NAME $DATA > $OUT/logs/$NAME.check.log 2>&1 \
    && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_by_tag $OUT/$NAME $DATA > $OUT/logs/$NAME.check_by_tag.log 2>&1 \
    && PYTHONPATH=. taskset -c $CORES $PY -B -m worldmodel.model.check_holds $OUT/$NAME $DATA > $OUT/logs/$NAME.check_holds.log 2>&1
    echo "$NAME exit $? $(date -u +%FT%TZ)" >> $OUT/logs/DONE
done
