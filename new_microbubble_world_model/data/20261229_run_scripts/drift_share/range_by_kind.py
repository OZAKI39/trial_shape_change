"""README 第 71.7 节：第二条线“位置预测落在范围里的比例”没过的那一半，差在哪种动作上（只报，不是线；不算仿真，不用模型）。

用法（在本工程根目录；只要 numpy）：
    python3 data/20261229_run_scripts/drift_share/range_by_kind.py LINE_TWO_JSON OUT_JSON
LINE_TWO_JSON：同一个文件夹里的 lines.py 用 all 在检验分叉上写的（带 inside_range；同名的 .npz 里是每条样本）。

数法和 lines.py 里“落在范围里”的那一段相同：样本取 used 的（大团的起点、对着最大的团、一步以后团还在、三份模型都答得出），
差 = 模型说的位移 − 实际位移的长度，不超过“其余动作”的范围算落在里面。这里只把带坑的步（搬运的动作在 LINE_TWO_JSON 里已经
单独有数）按五个组合 × 长条的坑、圆的坑分开，每一格写：
    steps、inside、share、median_um       步数、落在范围里的步数和比例、差的中位数
    outside                               落在范围外的步数；其中 failed = 这一步真实失败的，wary = 失败的把握超过 HAZARD 的
                                          （闭环里这样的候选会被挡掉，位置不用），neither = 两样都不是的
另写 not_wary：只数失败的把握不超过 HAZARD 的步（闭环里会用到位置的那些）时，带坑的步落在范围里的比例。
"""

import json
import sys
from pathlib import Path

import numpy as np

HAZARD = 0.2                                         # 闭环配置的 hazard_max
PITS = dict(long_pits=("one_pair_long", "three_pair_long"), round_pits=("one_pair_round", "three_pair_round"))

line_json, out_json = sys.argv[1:]
made, each = json.loads(Path(line_json).read_text()), np.load(Path(line_json).with_suffix(".npz"))
limit = made["inside_range"]["ranges_um"]["other"]
apart = np.hypot(*(each["said_move_um"] - each["true_move_um"]).T)
wary = each["confidence"] > HAZARD
record = dict(line_json=line_json, range_um=limit, hazard=HAZARD, by_slot={})
for slot in sorted(set(each["slot"].tolist())):
    here = each["used"] & (each["slot"] == slot)
    one = {}
    for name, kinds in PITS.items():
        keep = here & np.isin(each["kind"], kinds)
        outside = keep & (apart > limit)
        one[name] = dict(steps=int(keep.sum()), inside=int((keep & ~outside).sum()), share=float((apart[keep] <= limit).mean()),
                         median_um=float(np.median(apart[keep])),
                         outside=dict(steps=int(outside.sum()), failed=int((outside & each["failed"]).sum()), wary=int((outside & wary).sum()),
                                      neither=int((outside & ~each["failed"] & ~wary).sum())))
    keep = here & np.isin(each["kind"], PITS["long_pits"] + PITS["round_pits"]) & ~wary
    one["not_wary"] = dict(steps=int(keep.sum()), inside=int((apart[keep] <= limit).sum()), share=float((apart[keep] <= limit).mean()))
    record["by_slot"][str(slot)] = one
    print(slot, json.dumps(one))
Path(out_json).write_text(json.dumps(record, indent=1))
