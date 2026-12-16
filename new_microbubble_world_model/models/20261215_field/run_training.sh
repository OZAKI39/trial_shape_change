#!/bin/bash
# 2026-12-15 “响应模型的改动清单：声场由公式算好交给模型”：两个模型各训练一次（随机数种子 0），在测试运行上检验，
# 再按样本里存下的标记分组报一遍。数据是 data/20261215_pretrain_512，不重新生成；网络大小和训练的数同 mix_in_seed0。
#   模型 A  field_seed0            configs/model_field.json 原样（改动 1、2、4）
#   模型 B  field_no_plates_seed0  configs/model_field_no_plates.json 原样（改动 1、2、3、4）
# 在另租的机器上跑（带 PyTorch 的环境建在仿真器环境之上）。先把样本真实位置上的声场算好存下（两个模型共用），
# 再两个模型同时训练：A 用 8 个快核（0–15 号），B 用 16 个慢核（16–31 号）。在工程根目录运行：bash models/20261215_field/run_training.sh
PY=/workspace/envs/worldmodel_torch/bin/python
DATA=data/20261215_pretrain_512
OUT=models/20261215_field

one() {  # one 名字 用哪几个核：训练 → 检验 → 分组统计
    PYTHONPATH=. taskset -c $2 $PY -B -m worldmodel.model.train $OUT/configs/$1.json $DATA $OUT/$1 > $OUT/logs/$1.train.log 2>&1 \
    && PYTHONPATH=. taskset -c $2 $PY -B -m worldmodel.model.check $OUT/$1 $DATA > $OUT/logs/$1.check.log 2>&1 \
    && PYTHONPATH=. taskset -c $2 $PY -B -m worldmodel.model.check_by_tag $OUT/$1 $DATA > $OUT/logs/$1.check_by_tag.log 2>&1
    echo "$1 exit $? $(date -u +%FT%TZ)" >> $OUT/logs/DONE
}

echo "start $(date -u +%FT%TZ)" > $OUT/logs/DONE
PYTHONPATH=. taskset -c 0-15 $PY -B -c "
import json, time
from worldmodel.model import data
started = time.time()
loaded = data.load('$DATA', json.load(open('$OUT/configs/field_seed0.json')))
print('field', tuple(loaded['x']['field'].shape), 'seconds', round(time.time() - started, 1))
" > $OUT/logs/field_cache.log 2>&1
echo "field cache exit $? $(date -u +%FT%TZ)" >> $OUT/logs/DONE
one field_seed0 0-15 &
one field_no_plates_seed0 16-31 &
wait
echo "end $(date -u +%FT%TZ)" >> $OUT/logs/DONE
