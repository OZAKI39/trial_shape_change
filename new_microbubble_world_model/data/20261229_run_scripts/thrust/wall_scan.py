"""离线扫描的统计（wall_scan.sh 的最后一步）：每个 wall_strength 的取值下，模型的位置预测差的中位数。

用法（在本工程根目录）：python data/20261229_run_scripts/thrust/wall_scan.py SCAN_DIR STARTS_JSON
    SCAN_DIR      wall_scan.sh 写的：SCAN_DIR/<哪一份记录>/retold_wall_<取值>.json
    STARTS_JSON   planner/thrust.py 的 combos 写的每个起点一行的表（取各团在芯片上、在血管里的减慢倍数）
位置预测差：一个动作做完以后，几个种子的模型说的位置的平均，和下一次决策时量到的位置之间的距离（微米）。全关的步不在内
（retold 不问全关的步）。写 SCAN_DIR/WALL_SCAN.json：每份记录、每个团：各个取值下的中位数、中位数最小的取值、团自己的 wall_strength
（own）、把它在血管里的减慢倍数换成芯片上同样倍数的 wall_strength（as_in_vessel）。
"""

import json
import sys
from pathlib import Path

import numpy as np

scan_dir = Path(sys.argv[1])
starts = {row["seed"]: row for row in json.loads(Path(sys.argv[2]).read_text())}
made = {}
for folder in sorted(path for path in scan_dir.iterdir() if path.is_dir()):
    errors = {}                                                   # {团: {取值: [各个动作的位置预测差]}}
    for file in sorted(folder.glob("retold_wall_*.json")):
        told = json.loads(file.read_text())
        for task in told["tasks"]:
            for action in task["actions"]:
                if action["measured"] is not None:
                    said = np.mean([action["told"]["along_um"], action["told"]["across_um"]], axis=1)
                    seen = np.array([action["measured"]["along_um"], action["measured"]["across_um"]])
                    errors.setdefault(task["seed"], {}).setdefault(told["wall_given"], []).append(float(np.linalg.norm(said - seen)))
    errors["all"] = {wall: sum((errors[seed][wall] for seed in errors), []) for wall in next(iter(errors.values()))}
    made[folder.name] = {}
    for seed, by_wall in errors.items():
        walls = sorted(by_wall)
        medians = [float(np.median(by_wall[wall])) for wall in walls]
        one = dict(actions=len(by_wall[walls[0]]), wall_given=walls, median_position_error_um=medians, smallest_at=walls[int(np.argmin(medians))])
        if seed != "all":
            start = starts[seed]
            one.update(own=start["wall_strength"], slow_factor=start["slow_factor"], slow_factor_in_vessel=start["slow_factor_in_vessel"],
                       as_in_vessel=(start["slow_factor_in_vessel"] - 1) / (start["k_chip"] - 1))
        made[folder.name][str(seed)] = one
        print(folder.name, seed, one["actions"], "actions; smallest at", one["smallest_at"],
              "; own", round(one.get("own", np.nan), 3), "; as in vessel", round(one.get("as_in_vessel", np.nan), 4),
              "; medians", " ".join(f"{value:.1f}" for value in medians))
(scan_dir / "WALL_SCAN.json").write_text(json.dumps(made, indent=1) + "\n")
