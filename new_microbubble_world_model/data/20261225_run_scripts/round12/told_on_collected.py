"""README 第 62 节，过关线 12-2 没过以后多查的一件事：模型在自己训练过的步上学没学到“强的线形声阱把偏离中心的团往外推”。只读记录。

用法（在本工程根目录；只要 numpy）：python data/20261225_run_scripts/round12/told_on_collected.py CHECKS_DIR OUT_JSON
    CHECKS_DIR = data/20261225_off_centre_checks，里面先要有两份重答（planner/closed_loop.py 的 retold；笔记本上算的）：
        retold_off_centre_collected.json    新模型重答 480 条收数据的任务里执行过的每个动作
        retold_default_collected.json       默认模型重答同一批

只看单步的动作里强的线形声阱（候选 5–8）、做完以后量得到团的那些步（搬运是两步的动作，重答和当时的回答不一样，不比）。
OUT_JSON 里两个模型各一项：
    steps                          一共几步
    measured、said                 沿通道漂移对这一步之前团离芯片中心的位置拟合的直线（slope、intercept_um）：量到的、模型说的（三份的平均）
    far                            离中心 FAR_UM 微米以外的步：steps、measured_outward_um、said_outward_um（往外漂的平均；往外 = 漂移 × 位置的正负号）
    far_strong_stretch             同上，只算强拉长（候选 5）
"""
import json
import sys
from pathlib import Path

import numpy as np

STRONG_LINES, STRONG_STRETCH = (5, 6, 7, 8), 5
FAR_UM = 100.0

checks, record = Path(sys.argv[1]), {}
for name in ("off_centre", "default"):
    tasks = json.loads((checks / f"retold_{name}_collected.json").read_text())["tasks"]
    acts = [act for task in tasks for act in task["actions"] if act["candidate"] in STRONG_LINES and act["measured"] is not None]
    place = np.array([act["state"]["along_um"] for act in acts])
    measured = np.array([act["measured"]["along_um"] for act in acts]) - place
    said = np.array([np.mean(act["told"]["along_um"]) for act in acts]) - place
    stretch = np.array([act["candidate"] == STRONG_STRETCH for act in acts])
    outward, far = np.sign(place), np.abs(place) >= FAR_UM
    line = lambda drift: dict(zip(("slope", "intercept_um"), map(float, np.polyfit(place, drift, 1))))
    some = lambda rows: dict(steps=int(rows.sum()), measured_outward_um=float((measured * outward)[rows].mean()), said_outward_um=float((said * outward)[rows].mean()))
    record[name] = dict(steps=len(acts), measured=line(measured), said=line(said), far=some(far), far_strong_stretch=some(far & stretch))
Path(sys.argv[2]).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record, indent=1))
