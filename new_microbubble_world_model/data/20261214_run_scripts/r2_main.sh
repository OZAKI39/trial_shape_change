#!/bin/bash
# 2026-12-14 第二轮排队：先做“声阱挪一下”的核对（几分钟），再跑 48 条小批。
L=/workspace/scratch/round2_20261214
$L/r2_drag.sh > $L/r2_drag.log 2>&1
$L/r2_batch.sh > $L/r2_batch.log 2>&1
echo MAIN_DONE
