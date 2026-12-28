"""长条坑偏开团心多远、团就朝它走多少：README 第 67 节的离线核对（用户 2026-12-28 “对第 66 节的答复，和下一步”第三部分），
和这一轮闭环以后要报的 g、s。只读闭环的记录，不跑仿真、不跑模型。

用法（在本工程根目录）：
    python -B data/20261228_run_scripts/integral_hold/pull_readings.py STATES_JSON OUT_JSON NAME=LOOP_DIR [NAME=LOOP_DIR ...]
    STATES_JSON = data/20261220_large_test_starts/FORK_STATES.json（只取它的 pair_axes：芯片的 helmet 各对喇叭连线的方向）
    LOOP_DIR    = 一遍闭环的文件夹（有 TASKS.json、tasks/<任务>/RESULT.json 和 steps/choice_XX.json）；NAME 是给它起的名字

OUT_JSON 每一遍一项，里面按坑的种类分（PITS：三对的长条坑 = 候选 5–8，一对的长条坑 = 候选 0–3），各有两种算法：
    toward        用户的算法：只取坑偏开团心不少于 OFFSET_MIN_UM 的动作，y = 相机看到的位移在“团心 → 坑”方向上的分量，x = 偏开的距离 d，
                  拟一条直线 y = g × d − s。actions 次数、g、s、correlation 相关系数、share_toward 朝坑走（y > 0）的动作占比。
    along_normal  程序作者的算法（积分控制实际用的量；只适用于长条的坑）：长条的坑只在零线的法向 n 上拉团，所以两边都投影到 n 上——
                  y = 位移 · n，x = 偏开的那一段 · n，全部动作（连过团心的）一起拟 y = g × x + push ×（n 沿通道的分量）：g = 坑沿法向
                  偏开 1 微米、团朝它走几微米；push = 零线横跨通道时团每个动作被推力带走多少微米。actions、actions_off_centre
                  （|x| 不少于 OFFSET_MIN_UM 的）、g、push_um、r2（拟合优度）。s ÷ g 的对应量是 push ÷ g = 稳下来时坑要偏开多远。
    each          每个动作一行：[偏开的距离 d, 朝坑走了多少, 偏开的那一段 · n, 位移 · n, n 沿通道的分量]（画图用）
"""
import json
import sys
from pathlib import Path

import numpy as np

OFFSET_MIN_UM = 5.0                                                   # 用户的算法：坑至少偏开团心这么远才算
PITS = {"long pit, three pairs": (5, 6, 7, 8), "long pit, one pair": (0, 1, 2, 3)}


def actions_of(loop_dir, axes):
    """一遍闭环里每个长条坑的动作：{坑的种类: [[d, 朝坑走了多少, 偏开 · n, 位移 · n, n 沿通道的分量], ...]}。
    axes：各对喇叭连线的方向（横、沿）；零线垂直于连线，所以连线方向就是零线的法向 n。"""
    loop_dir, made = Path(loop_dir), {pit: [] for pit in PITS}
    for name in json.loads((loop_dir / "TASKS.json").read_text()):
        result = loop_dir / "tasks" / name / "RESULT.json"
        if not result.is_file():
            continue
        for step in json.loads(result.read_text())["history"]:
            pit = next((pit for pit, numbers in PITS.items() if step["candidate"] in numbers), None)
            if pit is None or "seen" not in step:
                continue
            trap = json.loads((loop_dir / "tasks" / name / "steps" / f"choice_{step['step']:02d}.json").read_text())["trap"]
            normal = axes[trap["trap_pair"]]                              # （横、沿）
            if "zero_line_rad" in trap:                                   # 按需要求解：零线的严格方向
                normal = np.array([-np.sin(trap["zero_line_rad"]), np.cos(trap["zero_line_rad"])])
            way = np.array([np.cos(trap["aim_direction_rad"]), np.sin(trap["aim_direction_rad"])])   # 团心 → 坑（横、沿）
            moved = np.array(step["seen"]["move_um"])[::-1]              # 相机看到的位移（横、沿）
            made[pit].append([trap["aim_offset_um"], float(moved @ way), float(trap["aim_offset_um"] * way @ normal), float(moved @ normal),
                              float(normal[1])])
    return made


def fitted(each):
    """一种坑的两种算法（见本文件开头）。动作太少、拟不了直线时那一种算法只有 actions。"""
    each = np.array(each).reshape(-1, 5)
    off = each[each[:, 0] >= OFFSET_MIN_UM]
    toward = dict(actions=len(off))
    if len(off) >= 3:
        g, minus_s = np.polyfit(off[:, 0], off[:, 1], 1)
        toward.update(g=float(g), s=float(-minus_s), correlation=float(np.corrcoef(off[:, 0], off[:, 1])[0, 1]),
                      share_toward=float(np.mean(off[:, 1] > 0)))
    normal = dict(actions=len(each), actions_off_centre=int(np.sum(np.abs(each[:, 2]) >= OFFSET_MIN_UM)))
    if len(each) >= 3:
        inputs = each[:, [2, 4]]
        (g, push), *_ = np.linalg.lstsq(inputs, each[:, 3], rcond=None)
        left = each[:, 3] - inputs @ np.array([g, push])
        normal.update(g=float(g), push_um=float(push), r2=float(1 - (left**2).sum() / ((each[:, 3] - each[:, 3].mean())**2).sum()))
    return dict(toward=toward, along_normal=normal, each=each.tolist())


def main(states_json, out_json, *named):
    axes = np.array(json.loads(Path(states_json).read_text())["pair_axes"])
    record = dict(what="长条坑偏开团心多远、团就朝它走多少（data/20261228_run_scripts/integral_hold/pull_readings.py）",
                  offset_min_um=OFFSET_MIN_UM, loops={})
    for one in named:
        name, loop_dir = one.split("=", 1)
        record["loops"][name] = dict(folder=loop_dir, **{pit: fitted(each) for pit, each in actions_of(loop_dir, axes).items()})
        for pit in PITS:
            mine = record["loops"][name][pit]
            show = lambda some: {key: (round(value, 2) if isinstance(value, float) else value) for key, value in some.items()}
            print(name, "|", pit, "| toward:", show(mine["toward"]), "| along normal:", show(mine["along_normal"]))
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
