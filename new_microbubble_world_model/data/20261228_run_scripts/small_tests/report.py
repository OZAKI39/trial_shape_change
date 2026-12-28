"""README 第 65 节两个小试验要报的数：每条任务一行、每个坡度和每种开法的小结、两条过关线，再加只报告不设线的几样。

用法（在本工程根目录；只读记录，不跑仿真、不跑模型）：
    python -B data/20261228_run_scripts/small_tests/report.py TESTS_DIR RANGE_JSON OUT_JSON
    TESTS_DIR  = data/20261228_small_tests（run.sh 写的各个文件夹，每个都 collect 过）
    RANGE_JSON = models/20261222_unit_tolerance/ERROR_RANGE.json（第 59 节的误差范围）

OUT_JSON 的内容：
    regression   0° 的回归（same_steps.py 写的 SAME_STEPS.json）
    slope        小试验一，每个坡度一项：tasks（每条任务一行）、total（任务数）、reached（结束时团心离目标位置不超过
                 criteria.reached_within_um 的条数，过关线数的是它）、interval_95（到位率的 95 % Wilson 区间）、success（RESULT.json 的 success：位置和形状都在容差里）、
                 ended_badly（因为出事、被甩或仿真提前结束而结束的）、errors（程序报错停下、没有 RESULT.json 的任务和日志的最后一行）、
                 passed（5°、10° 才有）、picked（每个候选被挑中的次数；off = 全关）、error_range（模型预测和实际的差落在第 59 节范围里的
                 条数和比例：planner/error_range.py 的 samples、inside）、
                 stay（稳住的 4 条：每一步团心挪了多少（沿、横，微米）、每一步以后离目标多远、最远离开多远、结束时多远）
    array        小试验二，每种开法一项：五组合起来，各项同上（到位数的是 RESULT.json 的 success，定义同第 60 节）；by_group 每组到位几条
    reference    参照：第 61 节打开显卡开关的那一遍里 model 的 18 条（data/20261224_closed_loop_exam_group_gpu），各项同 array 的一项
任务一行里：name、start、long、task（小试验一：stay 稳住 / with 顺着推力 / against 逆着推力；小试验二：组名）、reached_position、success、
    ended、steps、steps_allowed、position_error_um、shape_error_ln、split_cumulative、picked（每次决策挑的候选）、
    along_um、across_um（起点和每次决策以后的团心位置，相对目标；小试验一才记）。
collect 在这里只用来写出任务的清单和每种候选挑了几次；小试验一一个起点有三条搬运任务，它的成对比较（compared）认不开，不读。"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.planner import error_range

SLOPE_TASKS = ("stay", "with", "against")                             # tasks.goals.by_start 里每个起点的三个目标，依次是这三种
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
REFERENCE = Path("data/20261224_closed_loop_exam_group_gpu")          # 参照：第 61 节打开显卡开关的那一遍


def wilson(count, total, z=1.959964):
    """比例 count ÷ total 的 95 % Wilson 区间 [低, 高]。"""
    share, spread = count / total, z * np.sqrt(count * (total - count) / total + z * z / 4) / total
    return [float((share + z * z / (2 * total) - spread) / (1 + z * z / total)), float((share + z * z / (2 * total) + spread) / (1 + z * z / total))]


def badly(ended):
    """一条任务是不是因为出事、被甩或仿真提前结束而结束的（同 closed_loop.py collect 的判据 2-1）。"""
    return ended.startswith(("event", "simulation ended")) or ended == "flung"


def rows_of(folder, task_of, within_um, paths=False):
    """一个闭环文件夹里每条任务一行（见本文件开头），和程序报错停下的任务（名字: 日志的最后一行）。"""
    rows, errors = [], {}
    for name in json.loads((folder / "TASKS.json").read_text()):
        task_dir = folder / "tasks" / name
        if json.loads((task_dir / "TASK.json").read_text())["controller"] != "model":   # 参照的那一遍里还有手工规则的任务，不读
            continue
        if not (task_dir / "RESULT.json").is_file():
            lines = [line for line in (task_dir / "log.txt").read_text(errors="replace").splitlines() if line.strip()] if (task_dir / "log.txt").is_file() else []
            errors[name] = lines[-1][:400] if lines else "no log"
            continue
        one, task = json.loads((task_dir / "RESULT.json").read_text()), json.loads((task_dir / "TASK.json").read_text())
        state, goal = one["state"], one["goal"]
        away = float(np.hypot(state["along_um"] - goal["along_um"], state["across_um"] - goal["across_um"])) if state is not None and "along_um" in goal else None
        row = dict(name=name, start=one["seed"], long=one["long"], task=task_of(task), reached_position=bool(away is not None and away <= within_um),
                   success=one["success"], ended=one["ended"], steps=one["steps"], steps_allowed=goal["steps"], position_error_um=away,
                   shape_error_ln=None if state is None else state["ratio_ln"] - goal["ratio_ln"], split_cumulative=one.get("split_cumulative"),
                   picked=[step["candidate"] for step in one["history"]])
        if paths:
            states = [step["state"] for step in one["history"]] + ([state] if state is not None else [])
            row.update(along_um=[each["along_um"] - goal["along_um"] for each in states], across_um=[each["across_um"] - goal["across_um"] for each in states],
                       steps_at=[0] + np.cumsum([step.get("steps", 1) for step in one["history"]]).tolist()[:len(states) - 1])
        if goal.get("stay"):                                          # 稳住的任务：每一步旋钮团心挪了多少（样本里所控制的团一步前后的位置）
            samples = np.load(task_dir / "SAMPLES.npz")
            mine = np.flatnonzero((samples["step"] >= task["fork_step"]) & (samples["clump"] == 0))
            mine = mine[np.argsort(samples["step"][mine])]
            shift = samples["after"][mine, 0, :2] - samples["before"][mine, 0, :2]
            off = samples["after"][mine, 0, :2] - np.array([goal["along_um"], goal["across_um"]])
            row["stay"] = dict(shift_um=shift.tolist(), from_goal_um=np.hypot(*off.T).tolist(), largest_from_goal_um=float(np.hypot(*off.T).max()),
                               mean_shift_along_um=float(shift[:, 0].mean()), largest_shift_um=float(np.hypot(*shift.T).max()))
        rows.append(row)
    return rows, errors


def summary(rows, errors, folders, ranges, reached_key, needed=None):
    """一批任务的小结：到位几条（reached_key 那一列）、区间、出事的、报错的、每个候选挑了几次、落在误差范围里的比例；needed 给了就判过关线。"""
    reached, total = sum(one[reached_key] for one in rows), len(rows) + len(errors)
    bad = [one["name"] for one in rows if badly(one["ended"])]
    picked = {}
    for one in rows:
        for candidate in one["picked"]:
            picked["off" if candidate is None else str(candidate)] = picked.get("off" if candidate is None else str(candidate), 0) + 1
    some, counts = error_range.samples(folders, "model")
    made = dict(total=total, reached=reached, reached_share=reached / total, interval_95=wilson(reached, total),
                success=sum(one["success"] for one in rows), ended_badly=bad, errors=errors,
                not_reached=[f"{one['name']}: {one['ended']}" for one in rows if not one[reached_key]],
                picked=dict(sorted(picked.items(), key=lambda item: (item[0] == "off", int(item[0]) if item[0] != "off" else 0))),
                error_range=dict(samples=counts["kept"], inside=error_range.inside(some, ranges)))
    if needed is not None:
        made["passed"] = bool(reached >= needed and not bad)
        made["reached_needed"] = needed
    return made


tests_dir, range_json, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ranges = json.loads(range_json.read_text())["ranges"]
slope = {}
for folder in sorted(tests_dir.glob("slope_*deg"), key=lambda path: float(path.name[6:-3])):
    cfg = json.loads((folder / "config.json").read_text())
    tilt, criteria = cfg["run_changes"]["simulation"]["tilt_deg"], cfg["criteria"]
    rows, errors = rows_of(folder, lambda task: SLOPE_TASKS[task["goal_index"]], criteria["reached_within_um"], paths=True)
    slope[f"{tilt:g}"] = dict(summary(rows, errors, [folder], ranges, "reached_position", criteria["reached_min"] if tilt > 0 else None),
                              by_task={kind: sum(one["reached_position"] for one in rows if one["task"] == kind) for kind in SLOPE_TASKS},
                              stay={one["name"]: one["stay"] for one in rows if "stay" in one}, tasks=rows)


def five_groups(setting_dir, needed=None):
    """确认考试的五组合成一项（小试验二的一种开法，或者参照的那一遍）。"""
    rows, errors, folders, by_group = [], {}, [], {}
    for group in GROUPS:
        folder = setting_dir / group
        mine, wrong = rows_of(folder, lambda task: group, 20.0)
        rows, folders = rows + mine, folders + [folder]
        errors.update({f"{group}/{name}": line for name, line in wrong.items()})
        by_group[group] = dict(tasks=len(mine) + len(wrong), reached=sum(one["success"] for one in mine))
    return dict(summary(rows, errors, folders, ranges, "success", needed), by_group=by_group, tasks=rows)


array = {setting_dir.name[6:]: five_groups(setting_dir, json.loads((setting_dir / GROUPS[0] / "config.json").read_text())["criteria"]["total_model_reached_min"])
         for setting_dir in sorted(tests_dir.glob("array_*"))}
record = dict(what="README 第 65 节两个小试验的结果（data/20261228_run_scripts/small_tests/report.py）",
              regression=json.loads((tests_dir / "slope_regression" / "SAME_STEPS.json").read_text()), slope=slope, array=array,
              reference=dict(five_groups(REFERENCE), folder=str(REFERENCE)))
out_json.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
print("regression same:", record["regression"]["same"])
for name, part in (("slope", slope), ("array", array), ("reference", dict(chip_helmet=record["reference"]))):
    for key, one in part.items():
        print(name, key, {item: one[item] for item in ("total", "reached", "interval_95", "success", "ended_badly", "errors", "not_reached", "picked") if item in one},
              "passed:", one.get("passed"), one.get("by_task", one.get("by_group")))
        print("   error range:", json.dumps(one["error_range"]))
        for task, stay in one.get("stay", {}).items():
            print("   stay", task, {item: round(value, 1) for item, value in stay.items() if not isinstance(value, list)})
