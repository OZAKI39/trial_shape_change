"""探路时的试跑怎么看（“改动清单（第二轮）”改动 2）：一个起点上 14 种声阱各走 6 步以后，每个分叉每一步团的中心挪了多远（粒子位置的平均，
微米）、相机看到的面积和 ln(长 ÷ 宽)、有没有分裂。用法：python trial_summary.py TRIAL_DIR SEED FORK_STEP    读 TRIAL_DIR/runs/ 里这个起点的 14 个分叉。"""

import json
import sys
from pathlib import Path

import numpy as np

NAMES = ("line, one pair, 0 deg", "line, one pair, 45 deg", "line, one pair, 90 deg", "line, one pair, 135 deg", "point, two pairs",
         "line, three pairs, 0 deg", "line, three pairs, 45 deg", "line, three pairs, 90 deg", "line, three pairs, 135 deg", "point, three pairs",
         "point, three pairs, aimed across +", "point, three pairs, aimed along +", "point, three pairs, aimed across -", "point, three pairs, aimed along -")
trial, seed, first = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for candidate, name in enumerate(NAMES):
    folder = trial / "runs" / f"run_{seed + 8_000_000 * (candidate + 1):06d}"
    if not (folder / "RUN.json").is_file():
        print(candidate, name, "| not finished")
        continue
    record = json.loads((folder / "RUN.json").read_text())
    positions = np.load(folder / "trajectory.npz")["positions_m"] * 1e6
    centre = np.nanmean(positions[5 * first::5], axis=1)[:, :2]            # 分叉那一刻和以后每一步结束时
    made = np.load(folder / "samples.npz")
    after, there = made["after"][first:, 0], made["after_mask"][first:, 0]
    print(candidate, name, "| centre moved per step (um):", np.round(np.hypot(*np.diff(centre, axis=0).T)).tolist(),
          "| area after each step (um2):", np.where(there, after[:, 2], np.nan).round().tolist(),
          "| ln(length / width) after each step:", np.where(there, np.log(np.where(there, after[:, 3], 1.0) / np.where(there, after[:, 4], 1.0)), np.nan).round(2).tolist(),
          "| ended:", record["simulation"]["ended"])
