"""漂移量 b 的离线重放（README 第 66 节；用户 2026-12-28 “对第 65 节的答复，和下一步”第三部分）：不跑仿真、不跑模型，
只读一遍闭环的记录，看“每一步没算到的那一截”如果照规则记下来，模型的预测还差多少。

用法（在本工程根目录）：
    python -B data/20261228_run_scripts/drift_tests/replay.py RANGE_JSON MIX OUT_JSON NAME=LOOP_DIR [NAME=LOOP_DIR ...]
    RANGE_JSON = models/20261222_unit_tolerance/ERROR_RANGE.json（第 59 节的误差范围）；MIX = 更新的比例（0.5）；
    LOOP_DIR   = 一遍闭环的文件夹（读它的 TASKS.json 和每条任务的 RESULT.json）。

做法：每条任务里 b 从（0, 0）起（沿、横，微米/步）。按次序看每个做完的动作：
    差      = 相机看到的位移 − 模型原本说的位移（三份模型的平均：记录里的 said.move_um；全关的步按 0）
    带 b 的差 = 差 − b × 这个动作的步数
    然后照 planner/closed_loop.py 的 drift_after 更新 b（b ← b + MIX ×（差 ÷ 步数 − b））。
数“差的大小”（沿、横两个数的平方和开方）落在第 59 节范围里的次数：搬运的候选用搬运的范围，其余（连全关）用另一个范围。

OUT_JSON 每一遍一项：
    actions                 做完的动作数（连全关）
    inside、inside_with_b   不带 b、带 b 时落在范围里的次数
    along_mean_um、along_mean_with_b_um   沿通道的差的平均（每个动作）
    by_kind                 全关 off、保持用的候选 hold、搬运 transport 各一项：actions、steps、inside、inside_with_b，和每一步还差多少
                            （沿、横；差 ÷ 步数的平均）：per_step_um 不带 b、per_step_with_b_um 带 b
    drift_end_um            每条任务结束时的 b（沿、横）
    tasks                   每条任务每个动作一行：step、candidate、steps、difference_um、with_b_um、drift_um（这个动作之前的 b）
"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.planner import closed_loop

KINDS = ("off", "hold", "transport")


def replayed(loop_dir, ranges, mix):
    """一遍闭环的重放（见本文件开头）。ranges：{搬运不搬运: 位置的范围（微米）}。"""
    loop_dir = Path(loop_dir)
    moving = json.loads((loop_dir / "config.json").read_text())["transport"]["numbers"]
    rows, tasks, ends = [], {}, {}
    for name in json.loads((loop_dir / "TASKS.json").read_text()):
        drift = [0.0, 0.0]
        tasks[name] = []
        for one in json.loads((loop_dir / "tasks" / name / "RESULT.json").read_text())["history"]:
            if "seen" not in one:                                 # 任务不是正常结束时最后一个动作没有结果
                continue
            said = one["said"]["move_um"] if one["candidate"] is not None else [0.0, 0.0]
            gap = np.array(one["seen"]["move_um"]) - np.array(said)
            left = gap - np.array(drift) * one["steps"]
            kind = "off" if one["candidate"] is None else "transport" if one["candidate"] in moving else "hold"
            limit = ranges[kind == "transport"]
            rows.append(dict(kind=kind, steps=one["steps"], gap=gap, left=left, inside=bool(np.hypot(*gap) <= limit),
                             inside_with_b=bool(np.hypot(*left) <= limit)))
            tasks[name].append(dict(step=one["step"], candidate=one["candidate"], steps=one["steps"], difference_um=gap.tolist(),
                                    with_b_um=left.tolist(), drift_um=list(drift)))
            drift = closed_loop.drift_after(drift, mix, one["seen"]["move_um"], said, one["steps"])
        ends[name] = drift
    by_kind = {}
    for kind in KINDS:
        mine = [row for row in rows if row["kind"] == kind]
        by_kind[kind] = dict(actions=len(mine), steps=sum(row["steps"] for row in mine), inside=sum(row["inside"] for row in mine),
                             inside_with_b=sum(row["inside_with_b"] for row in mine))
        if mine:
            by_kind[kind].update(per_step_um=np.mean([row["gap"] / row["steps"] for row in mine], axis=0).tolist(),
                                 per_step_with_b_um=np.mean([row["left"] / row["steps"] for row in mine], axis=0).tolist())
    return dict(actions=len(rows), inside=sum(row["inside"] for row in rows), inside_with_b=sum(row["inside_with_b"] for row in rows),
                along_mean_um=float(np.mean([row["gap"][0] for row in rows])), along_mean_with_b_um=float(np.mean([row["left"][0] for row in rows])),
                by_kind=by_kind, drift_end_um=ends, tasks=tasks)


def main(range_json, mix, out_json, *named):
    listed = json.loads(Path(range_json).read_text())["ranges"]
    ranges = {True: listed["transport"]["position_um"]["range"], False: listed["other"]["position_um"]["range"]}
    made = dict(what="漂移量 b 的离线重放（data/20261228_run_scripts/drift_tests/replay.py；README 第 66 节）", mix=float(mix),
                range_um=dict(transport=ranges[True], other=ranges[False]), loops={})
    for one in named:
        name, loop_dir = one.split("=", 1)
        made["loops"][name] = dict(loop_dir=loop_dir, **replayed(loop_dir, ranges, float(mix)))
        got = made["loops"][name]
        print(f"{name}: inside {got['inside']} -> {got['inside_with_b']} of {got['actions']}; along mean {got['along_mean_um']:+.2f} -> "
              f"{got['along_mean_with_b_um']:+.2f} um per action")
        for kind, some in got["by_kind"].items():
            if some["actions"]:
                print(f"    {kind:9s} {some['actions']:3d} actions, inside {some['inside']:3d} -> {some['inside_with_b']:3d}; per step along "
                      f"{some['per_step_um'][0]:+.2f} -> {some['per_step_with_b_um'][0]:+.2f}, across {some['per_step_um'][1]:+.2f} -> "
                      f"{some['per_step_with_b_um'][1]:+.2f}")
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
