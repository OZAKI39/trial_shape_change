"""README 第 70 节：带推力的分叉跑完以后的三样记录，从下载回来的原始文件里数出来，写成一个 JSON（不算仿真，不要 PyTorch）。

用法（在本工程根目录）：
    python data/20261229_run_scripts/thrust/records.py COMBOS_JSON TRAIN_FORKS_DIR TRAIN_DATA_DIR EXAM_DIR OUT_JSON
COMBOS_JSON      planner/thrust.py 的 combos 写的各个组合
TRAIN_FORKS_DIR  进训练的分叉（data/20261229_thrust_forks：forks_<套>.log、launch/*.log、runs/）
TRAIN_DATA_DIR   并进训练集以后的样本文件夹（dataset_main_clump.npz）
EXAM_DIR         4 个考试起点的分叉（forks_exam.log、runs/、dataset_main_clump.npz）

写出的三样：
    sets          每一套分叉：几条、各种结局各几条、从 FORKS_START 到 FORKS_DONE 用了多少秒（launch/*.log 里的时刻）。pilot_low、
                  pilot_high 是量速度用的头 16 条（推力小的、推力大而减慢少的各一组）
    ended_early   没有正常跑完的分叉逐条：哪一套、编号、起点、第几个组合、第几种分叉、结局、跑了几步，和这个组合的坡度、方向、
                  减慢倍数、推力比
    free_drift    每个组合的自由漂移：那条“全关”分叉里主要的团每一步挪了多少（沿、横，微米；团心 = 主要的团变成的最大的团）。
                  first_step_um 是头一步（交给模型的就是它，model/data.py 的 free_drift），mean_um 是这条分叉各步的平均，
                  steps_um 是逐步的；first_step_times_slow_um = 头一步挪的距离 × 减慢倍数
一条分叉是哪个组合 = 它的起点和候选号（候选号 = FIRST_NUMBER + FORK_KINDS × 第几个组合 + 第几种分叉；分叉的编号 = 起点的种子 +
FORK_STRIDE ×（候选号 + 1），datagen/generate.py）。
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

FIRST_NUMBER, FORK_KINDS, FORK_STRIDE = 183, 43, 8_000_000   # 同 lines.py

combos_json, train_forks, train_data, exam_dir, out_json = sys.argv[1:6]
train_forks, exam_dir = Path(train_forks), Path(exam_dir)
combos = {(int(seed), combo["slot"]): combo for mine in json.loads(Path(combos_json).read_text()).values() for seed, some in mine.items() for combo in some}


def combination(start, slot):
    """这个组合的几个数（记录里每一行都带着）。"""
    combo = combos[(start, slot)]
    return dict(start=start, slot=slot, tilt_deg=combo["tilt_deg"], toward_deg=combo.get("toward_deg", 90.0), wall_strength=combo["wall_strength"],
                slow_factor=combo["slow_factor"], thrust_ratio=combo["thrust_ratio"])


times = {}                                           # 套的名字 → [开始, 结束]
for log in sorted((train_forks / "launch").glob("*.log")):
    for name, moment in re.findall(r"FORKS_(?:START|DONE) (\w+) .*?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", log.read_text()):
        times.setdefault(name, []).append(datetime.strptime(moment, "%Y-%m-%dT%H:%M:%SZ"))

sets, ended_early = {}, []
for folder, names in ((train_forks, ("pilot_low", "pilot_high", "large_a", "large_b", "small")), (exam_dir, ("exam",))):
    for name in names:
        ended = re.findall(r"run_(\d+): ([A-Z_]+),", (folder / f"forks_{name}.log").read_text())
        counts = {}
        for ident, status in ended:
            counts[status] = counts.get(status, 0) + 1
            if status != "PASS":
                run = json.loads((folder / "runs" / f"run_{ident}" / "RUN.json").read_text())
                behind = run["fork"]["candidate"] - FIRST_NUMBER
                ended_early.append(dict(set=name, run=int(ident), status=status, steps_done=run["steps_done"], steps_requested=run["steps_requested"],
                                        fork_kind=behind % FORK_KINDS, **combination(run["fork"]["seed"], behind // FORK_KINDS)))
        sets[name] = dict(forks=len(ended), statuses=counts, seconds=(times[name][-1] - times[name][0]).total_seconds())

free_drift = []
for name, folder in (("training", Path(train_data)), ("exam", exam_dir)):
    raw = np.load(folder / "dataset_main_clump.npz")
    behind = raw["fork_candidate"] - FIRST_NUMBER
    off = (behind >= 0) & (behind % FORK_KINDS == 0) & (raw["clump"] == 0)
    for ident in np.unique(raw["seed"][off]):
        rows = np.flatnonzero(off & (raw["seed"] == ident))
        rows = rows[np.argsort(raw["step"][rows])]
        rows = rows[raw["after_mask"][rows, 0]]                                 # 团还在的步
        moved = raw["after"][rows, 0, :2] - raw["before"][rows, 0, :2]
        one = combination(int(ident - FORK_STRIDE * (raw["fork_candidate"][rows[0]] + 1)), int(behind[rows[0]] // FORK_KINDS))
        free_drift.append(dict(set=name, run=int(ident), **one, steps=len(rows), first_step_um=moved[0].tolist(), mean_um=moved.mean(0).tolist(),
                               steps_um=moved.tolist(), first_step_times_slow_um=float(np.hypot(*moved[0]) * one["slow_factor"])))

Path(out_json).write_text(json.dumps(dict(
    what="README 第 70 节：带推力的分叉的三样记录（每一套几条、怎么结局、用了多久；没有正常跑完的逐条；每个组合的自由漂移），"
         "data/20261229_run_scripts/thrust/records.py 从原始文件里数的",
    sets=sets, ended_early=ended_early, free_drift=free_drift), ensure_ascii=False, indent=1))
print("sets", {name: (one["forks"], one["statuses"], one["seconds"]) for name, one in sets.items()})
print("ended early", len(ended_early), "free drift combinations", len(free_drift))
