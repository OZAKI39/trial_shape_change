#!/bin/bash
# 一条命令重训全部（2026-12-20，“改动清单（第四轮）：让模型认得危险，自己挑仿真，算出新动作”规矩 1；README 第 52 节）。
# 对外是一个模型，里面三块（模型 B、形状小网络、档次头）× 三个种子：用同一份数据、同一种分法一起重训、一起检验，最后给一张判据表。
# 以后每一轮往数据里加了分叉，都用这一个入口。
#
# 用法（在本工程根目录；PY = 带 PyTorch 的解释器，不给就是 python）：
#     PY=解释器 [ONLY=failure] bash tools/retrain_unit.sh OUT_DIR TRAIN_DATA [PREVIOUS_DIR]
# OUT_DIR      这一版模型的文件夹（models/<日期>_unit）：seed<k>/base、seed<k>/shape_net、seed<k>/combined，判据表 CRITERIA.json
# TRAIN_DATA   训练用的那一批样本（dataset_main_clump.npz 所在的文件夹）
# PREVIOUS_DIR 给了就是接着训：模型 B 的每个种子从这一版同一个种子的权重出发，定长、留最后一遍，大团样本在“失败”这一项里加权
#              （遍数、学习率、权重见 configs/unit.json 的 continue；2026-12-21 起，README 第 53 节），
#              形状小网络和档次头在同一份数据上从头重训；不给就是从头训练
# ONLY         接着训时另可以给（“改动清单（第五轮）”改动 2 的第一试）：只更新模型 B 里这一块的参数（failure = 失败出口的两层），其余冻住；
#              每个种子训完先核对别的出口逐位不变，形状小网络和档次头沿用 PREVIOUS_DIR 的，不重训（unit reuse）
# 别的数（三块各自的配置、几个种子、每个种子几个线程、检验用的样本、和哪个模型比、判据的界线）都在 configs/unit.json（换一份用 UNIT=…）。
#
# 做的事：
#   1. prepare：写每个种子的配置，补算声场文件里的漩涡数，数一数失败的步（COUNTS.json）
#   2. 每个种子（同时跑，各占一段 CPU 核）：模型 B → 形状小网络 → 档次头 → 整段检验（测试段和验证段，抽样连推）
#   3. 三个种子合抽、在验证段上定档次范围的阈值（check_levels）；和默认模型成对比较（compare_holds）；configs/unit.json 写了
#      reference_dirs（上一版）而且这一版不是它自己时，和上一版也比一次（只报告）
#   4. 判据表（unit criteria）：四条判据，另报“记住了没有”两行
# 每做完一件往 OUT_DIR/DONE 里记一行（做了什么、退出码、时刻）；已经有结果的那一件不重做，所以中途断了再跑一遍就接着做。
UNIT=${UNIT:-configs/unit.json}
PY=${PY:-python}
OUT=$1
TRAIN=$2
PREVIOUS=$3
[ -n "$OUT" ] && [ -n "$TRAIN" ] || { echo "用法：PY=解释器 bash tools/retrain_unit.sh OUT_DIR TRAIN_DATA [PREVIOUS_DIR]"; exit 1; }
export PYTHONPATH=.
mkdir -p $OUT/logs
mark() { echo "$1 $(date -u +%FT%TZ)" >> $OUT/DONE; }
value() { $PY -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" $UNIT $1; }
THREADS=$(value threads)
CHECK=$(value check_data)
SCOPE=$(value largest_fraction_min)

[ -z "$ONLY" ] || [ -n "$PREVIOUS" ] || { echo "ONLY 只在接着训（给了 PREVIOUS_DIR）时能用"; exit 1; }
mark "START unit=$UNIT train=$TRAIN previous=${PREVIOUS:-none} only=${ONLY:-all}"
[ -e $OUT/COUNTS.json ] || $PY -B -m worldmodel.model.unit prepare $UNIT $TRAIN $OUT $PREVIOUS $ONLY > $OUT/logs/prepare.log 2>&1
mark "prepare exit $?"
[ -e $OUT/COUNTS.json ] || exit 1

one_seed() {
    # 一个种子的三块和它的整段检验；$1 = 种子，$2 = 用哪几个 CPU 核
    local K=$1 RUN="taskset -c $2" S=$OUT/seed$1 C=$OUT/configs
    [ -e $S/base/model.pt ] || $RUN $PY -B -m worldmodel.model.train $C/model_seed$K.json $TRAIN $S/base > $OUT/logs/seed$K.base.log 2>&1
    mark "seed $K base exit $?"
    if [ -n "$ONLY" ] && [ ! -e $S/combined/level_head.pt ]; then
        $RUN $PY -B -m worldmodel.model.unit reuse $UNIT $OUT $PREVIOUS $K > $OUT/logs/seed$K.reuse.log 2>&1
        mark "seed $K reuse exit $?"
        [ -e $S/combined/level_head.pt ] || return                # 别的出口变了：这个种子到此为止，不另训形状小网络
    fi
    [ -e $S/shape_net/shape_net.pt ] || $RUN $PY -B -m worldmodel.model.shape_net $C/shape_net_seed$K.json $TRAIN $S/base $S/shape_net > $OUT/logs/seed$K.shape_net.log 2>&1
    mark "seed $K shape_net exit $?"
    [ -e $S/combined/level_head.pt ] || $RUN $PY -B -m worldmodel.model.level_head $C/level_head_seed$K.json $TRAIN $S/shape_net $S/combined > $OUT/logs/seed$K.level_head.log 2>&1
    mark "seed $K level_head exit $?"
    [ -e $S/combined/CHECK_HOLDS_SCOPE.npz ] || $RUN $PY -B -m worldmodel.model.check_holds $S/combined $CHECK --largest-fraction-min $SCOPE > $OUT/logs/seed$K.check_holds.log 2>&1
    mark "seed $K check_holds exit $?"
}

FIRST=0
NEW=""
for FILE in $OUT/configs/model_seed*.json; do
    K=${FILE##*seed}
    K=${K%.json}
    ( one_seed $K $FIRST-$((FIRST + THREADS - 1)) ) &
    FIRST=$((FIRST + THREADS))
    NEW="$NEW $OUT/seed$K/combined"
done
wait
mark "all seeds done"

$PY -B -m worldmodel.model.check_levels $OUT $NEW --largest-fraction-min $SCOPE > $OUT/logs/check_levels.log 2>&1
mark "check_levels exit $?"
OLD=$($PY -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['default_dirs']))" $UNIT)
$PY -B -m worldmodel.model.compare_holds $OUT/COMPARE_HOLDS_with_default.json --old $OLD --new $NEW > $OUT/logs/compare_holds.log 2>&1
mark "compare_holds exit $?"
REFERENCE=$($PY -c "import json, sys; print(' '.join(json.load(open(sys.argv[1])).get('reference_dirs', [])))" $UNIT)
if [ -n "$REFERENCE" ] && [ "$REFERENCE" != "$(echo $NEW)" ]; then
    $PY -B -m worldmodel.model.compare_holds $OUT/COMPARE_HOLDS_with_reference.json --old $REFERENCE --new $NEW > $OUT/logs/compare_holds_reference.log 2>&1
    mark "compare_holds with the reference exit $?"
fi
$PY -B -m worldmodel.model.unit criteria $UNIT $OUT > $OUT/logs/criteria.log 2>&1
mark "criteria exit $?"
mark "UNIT_DONE"
