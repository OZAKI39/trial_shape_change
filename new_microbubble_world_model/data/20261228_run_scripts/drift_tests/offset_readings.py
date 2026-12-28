"""“抵住浮力，团要离阱心多远”的两种算法差在哪（README 第 66 节；只读第 65 节的 FORCES_*.npz，不重算力）。

用法（在本工程根目录，仿真器的环境）：
    python -B data/20261228_run_scripts/drift_tests/offset_readings.py RIG_JSON FORCES_DIR OUT_JSON
    RIG_JSON = configs/vessel_rig.json；FORCES_DIR = data/20261228_force_account_solved

两种算法都是：保持用的每个声阱，团沿管顶的切向离阱心多远时，指回阱心的力头一次够到浮力沿切向的分量（一格 12.5 微米，两格之间
线性内插）；各个声阱里取最小的，四个团里取最大的。差别只在看哪一边：
    both_sides_larger   force_account.py 的 collect（第 65 节报的数）：往前、往后两边各算一次，取大的那个
    pushed_side         用户重算的做法：只看浮力把团推过去的那一边（团实际停的那一边）
声阱前后不完全对称，所以两个数不一样。OUT_JSON：每种读法（direct 只算声场直接给的、whole 整份声力）× 每种算法的
largest_um、路线上每个点的数 by_point_um、超过 hold_offset_max_um 的点（沿路线的距离，毫米）。
"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.vessel import force_account


def one_side(back, moved_um, need, forward):
    """团朝一边（forward 为真 = 往前）离阱心多远时，指回阱心的力头一次够到 need（点 × 声阱；够不到 = inf）。"""
    middle = int(np.flatnonzero(moved_um == 0)[0])
    rows = np.arange(middle, len(moved_um)) if forward else np.arange(middle, -1, -1)
    far, force = np.abs(moved_um[rows]), back[:, rows]
    made = np.full((back.shape[0], back.shape[2]), np.inf)
    for point, trap in np.ndindex(*made.shape):
        hit = np.flatnonzero(force[point, :, trap] >= need[point])
        if len(hit):
            k = max(int(hit[0]), 1)
            made[point, trap] = far[k - 1] + (need[point] - force[point, k - 1, trap]) / (force[point, k, trap] - force[point, k - 1, trap]) * (far[k] - far[k - 1])
    return made


rig_json, forces_dir, out_json = sys.argv[1:]
cfg = json.loads(Path(rig_json).read_text())
account, way = cfg["account"], force_account.route(cfg)
distance_mm = json.loads((Path(forces_dir) / "ROUTE.json").read_text())["distance_mm"]
values = {}
for number in account["starts"]:
    data = np.load(Path(forces_dir) / f"FORCES_{number:06d}.npz")
    moved_um, uphill = data["displacement_um"], data["buoyancy_N"] @ way["tangent"].T
    hold = data["trap_candidates"][:, np.isin(data["candidates"], account["hold_candidates"])].any(axis=1)
    for reading, force_N in (("direct", data["primary_N"]), ("whole", data["primary_N"] + data["secondary_N"])):
        back = force_account.restoring(force_N, way["tangent"], moved_um)
        ahead, behind = (one_side(back, moved_um, np.abs(uphill), forward)[:, hold] for forward in (True, False))
        values.setdefault((reading, "both_sides_larger"), []).append(np.maximum(ahead, behind).min(axis=1))
        values.setdefault((reading, "pushed_side"), []).append(np.where(uphill[:, None] > 0, ahead, behind).min(axis=1))
made = dict(what="“抵住浮力要离阱心多远”的两种算法（data/20261228_run_scripts/drift_tests/offset_readings.py；README 第 66 节）",
            forces_dir=forces_dir, line_um=account["hold_offset_max_um"], distance_mm=distance_mm, readings={})
for (reading, method), some in values.items():
    worst = np.max(some, axis=0)                                      # 四个团里最大的
    over = np.flatnonzero(worst > account["hold_offset_max_um"])
    made["readings"].setdefault(reading, {})[method] = dict(largest_um=float(worst.max()), over_line=len(over),
                                                             over_line_at_mm=[distance_mm[p] for p in over], by_point_um=worst.tolist())
    print(reading, method, f"largest {worst.max():.1f} um, over the line at {len(over)} points:", [f"{distance_mm[p]:.2f} mm {worst[p]:.1f}" for p in over])
Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")
