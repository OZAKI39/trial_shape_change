#!/bin/bash
# 2026-12-16 模型 A、B 各再训练两次，只换随机数种子（1 和 2），别的和 run_training.sh 里的种子 0 完全一样：
# 同一批数据 data/20261215_pretrain_512（不重新生成，存好的声场文件沿用），同样的网络大小和训练的数，
# 训练完同样在测试运行上检验，再按样本里存下的标记分组报一遍。用来看 A、B 的差别有多少只是随机数种子带来的。
#   模型 A  field_seed1、field_seed2                      configs/model_field.json，只改 training.seed
#   模型 B  field_no_plates_seed1、field_no_plates_seed2  configs/model_field_no_plates.json，只改 training.seed
# 在另租的机器上跑，分两队同时进行，和种子 0 那次用的核一样：A 的两次排在 8 个快核（0–15 号）上一个接一个，
# B 的两次排在 16 个慢核（16–31 号）上一个接一个。在工程根目录运行：bash models/20261215_field/run_seeds.sh
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
OUT=models/20261215_field

one() {  # one 名字 用哪几个核：训练 → 检验 → 分组统计
    PYTHONPATH=. taskset -c $2 $PY -B -m worldmodel.model.train $OUT/configs/$1.json $DATA $OUT/$1 > $OUT/logs/$1.train.log 2>&1 \
    && PYTHONPATH=. taskset -c $2 $PY -B -m worldmodel.model.check $OUT/$1 $DATA > $OUT/logs/$1.check.log 2>&1 \
    && PYTHONPATH=. taskset -c $2 $PY -B -m worldmodel.model.check_by_tag $OUT/$1 $DATA > $OUT/logs/$1.check_by_tag.log 2>&1
    echo "$1 exit $? $(date -u +%FT%TZ)" >> $OUT/logs/DONE_seeds
}

echo "start $(date -u +%FT%TZ)" > $OUT/logs/DONE_seeds
(one field_seed1 0-15; one field_seed2 0-15) &
(one field_no_plates_seed1 16-31; one field_no_plates_seed2 16-31) &
wait
echo "end $(date -u +%FT%TZ)" >> $OUT/logs/DONE_seeds
