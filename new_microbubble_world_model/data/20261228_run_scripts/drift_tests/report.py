"""README 第 66 节三个闭环试验要报的数：每条任务一行、每一遍的小结和过关线，再加只报告不设线的几样。

用法（在本工程根目录；只读记录，不跑仿真、不跑模型）：
    python -B data/20261228_run_scripts/drift_tests/report.py TESTS_DIR RANGE_JSON OUT_JSON
    TESTS_DIR  = data/20261228_drift_tests（run.sh 写的各个文件夹）
    RANGE_JSON = models/20261222_unit_tolerance/ERROR_RANGE.json（第 59 节的误差范围）

OUT_JSON 的内容：
    regression   0° 的回归（small_tests/same_steps.py 写的 SAME_STEPS.json）：不写 drift 一节时和原来的记录是不是每一步相同
    slope        试验一“只加坡，重做”：{坡度: {feedback 甲（b 初值 0）, planned 乙（规划给初值）, before 第 65 节不带 b 的那一遍}}；
                 0° 没有乙
    exam         试验二“平放的考试”：五组合起来；reference = 第 61 节打开显卡开关的那一遍
    rehearsal    试验三“排练”（跑了才有）
每一遍一项：total、reached（过关线数的那一列：试验一、三是结束时团心离目标位置不超过 criteria.reached_within_um，试验二是 RESULT.json
    的 success）、interval_95（到位率的 95 % Wilson 区间）、success、ended_badly（因为出事、被甩或仿真提前结束而结束的）、errors（程序
    报错停下、没有 RESULT.json 的任务和日志的最后一行）、not_reached、passed 和 reached_needed、steps（各条任务的步数加起来）、
    picked（每个候选被挑中的次数；off = 全关）、by_task 或 by_group（每种任务、每组到位几条）、
    predictions（模型的位置预测和实际的差：actions 做完的动作数（连全关）；inside、inside_with_b 差的大小落在第 59 节范围里的次数，
        不带 b、带 b（带 b 的差 = 差 − 这次决策用的 b × 步数；没有 b 的那几遍只有前一个）；by_kind：全关 off、保持用的候选 hold、
        搬运 transport 各自的 actions、inside、inside_with_b 和每一步还差多少 per_step_um、per_step_with_b_um（沿、横）），
    drift（带 b 的才有：start_um 初值；end_um 各条任务结束时的 b（沿、横）的平均和最小、最大；settled_after 每条任务从第几次决策起
        b 的沿通道分量一直留在“最后 4 次决策的平均”上下 SETTLED_UM 以内（从 0 数），各条任务的中位数和最大），
    held（带 b 的才有：保持用的候选被挑中 picked 次，其中零线／对准点偏开团心的 off_centre 次（偏开不少于 SHARE_MIN_UM 的
        off_centre_clearly 次；照旧过团心的：瞄的位置离团心超过 transport.ahead_um 的 aimed_too_far 次、当前路标不管位置的
        no_position 次），偏了多远 offset_um 的平均和最大；
        share = 这些动作里位移在“朝声阱”方向上的分量 ÷ 偏开的距离：said 模型原本说的、seen 相机看到的（只算偏开不少于
        SHARE_MIN_UM 的；按坑的种类分开（PITS）：次数、中位数、四分位数、每个动作的数 each；1 = 正好走到坑底）），
    stay（稳住的任务每条一项：largest_from_goal_um 团离目标最远到过多少（每一步旋钮以后量一次）、end_from_goal_um 结束时多少、
        from_goal_um 每一步以后的），
    overshoot（搬运的任务每条一项：过头最多多少微米——沿搬运方向越过目标的距离，每次决策时量；没越过是 0），
    tasks（每条任务一行：name、start、long、task、reached_position、success、ended、steps、steps_allowed、position_error_um、
        shape_error_ln、split_cumulative、picked、drift_um（每次决策用的 b）、held_at（每次决策保持用的候选偏开团心多远、朝哪边）、
        along_um、across_um（起点和每次决策以后的团心位置，相对目标）、steps_at）。
"""
import json
import sys
from pathlib import Path

import numpy as np

SLOPE_TASKS = ("stay", "with", "against")                             # tasks.goals.by_start 里每个起点的三个目标，依次是这三种
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
REFERENCE = Path("data/20261224_closed_loop_exam_group_gpu")          # 试验二的参照：第 61 节打开显卡开关的那一遍
BEFORE = Path("data/20261228_small_tests")                            # 第 65 节不带 b 的那一遍
SETTLED_UM = 2.0                                                      # b 算“稳下来了”：以后一直留在最后几次的平均上下这么多微米/步以内
SETTLED_LAST = 4                                                      # “最后几次”是几次决策
SHARE_MIN_UM = 5.0                                                    # 算 share 时声阱至少偏开团心这么远
PITS = {"long pit, one pair": (0, 1, 2, 3), "round pit, one pair": (4,), "long pit, three pairs": (5, 6, 7, 8), "round pit, three pairs": (9,)}   # 保持用的候选（0–9）按坑的种类分


def wilson(count, total, z=1.959964):
    """比例 count ÷ total 的 95 % Wilson 区间 [低, 高]。"""
    share, spread = count / total, z * np.sqrt(count * (total - count) / total + z * z / 4) / total
    return [float((share + z * z / (2 * total) - spread) / (1 + z * z / total)), float((share + z * z / (2 * total) + spread) / (1 + z * z / total))]


def badly(ended):
    """一条任务是不是因为出事、被甩或仿真提前结束而结束的（同 closed_loop.py collect 的判据 2-1）。"""
    return ended.startswith(("event", "simulation ended")) or ended == "flung"


def rows_of(folder, task_of, within_um):
    """一个闭环文件夹里每条任务一行（见本文件开头）、每个做完的动作一行，和程序报错停下的任务（名字: 日志的最后一行）。"""
    rows, actions, errors = [], [], {}
    moving = json.loads((folder / "config.json").read_text())["transport"]["numbers"]
    for name in json.loads((folder / "TASKS.json").read_text()):
        task_dir = folder / "tasks" / name
        task = json.loads((task_dir / "TASK.json").read_text())
        if task["controller"] != "model":                            # 参照的那一遍里还有手工规则的任务，不读
            continue
        if not (task_dir / "RESULT.json").is_file():
            lines = [line for line in (task_dir / "log.txt").read_text(errors="replace").splitlines() if line.strip()] if (task_dir / "log.txt").is_file() else []
            errors[name] = lines[-1][:400] if lines else "no log"
            continue
        one = json.loads((task_dir / "RESULT.json").read_text())
        state, goal, history = one["state"], one["goal"], one["history"]
        placed = "along_um" in goal
        away = float(np.hypot(state["along_um"] - goal["along_um"], state["across_um"] - goal["across_um"])) if state is not None and placed else None
        row = dict(name=name, start=one["seed"], long=one["long"], task=task_of(task), reached_position=bool(away is not None and away <= within_um),
                   success=one["success"], ended=one["ended"], steps=one["steps"], steps_allowed=goal["steps"], position_error_um=away,
                   shape_error_ln=None if state is None else state["ratio_ln"] - goal["ratio_ln"], split_cumulative=one.get("split_cumulative"),
                   picked=[step["candidate"] for step in history])
        if history and "drift_um" in history[0]:
            row.update(drift_um=[step["drift_um"] for step in history], held_at=[step["held_at"] for step in history])
        if placed:
            states = [step["state"] for step in history] + ([state] if state is not None else [])
            row.update(along_um=[each["along_um"] - goal["along_um"] for each in states], across_um=[each["across_um"] - goal["across_um"] for each in states],
                       steps_at=[0] + np.cumsum([step.get("steps", 1) for step in history]).tolist()[:len(states) - 1])
            if not goal.get("stay") and history:                      # 搬运的任务：沿搬运方向越过目标最多多少
                way = -np.array([row["along_um"][0], row["across_um"][0]])
                past = (np.column_stack([row["along_um"], row["across_um"]]) @ way) / max(float(np.hypot(*way)), 1e-9)
                row["overshoot_um"] = float(max(past.max(), 0.0))
        if goal.get("stay"):                                          # 稳住的任务：每一步旋钮以后团心离目标多远（样本里所控制的团一步以后的位置）
            samples = np.load(task_dir / "SAMPLES.npz")
            mine = np.flatnonzero((samples["step"] >= task["fork_step"]) & (samples["clump"] == 0))
            mine = mine[np.argsort(samples["step"][mine])]
            off = np.hypot(*(samples["after"][mine, 0, :2] - np.array([goal["along_um"], goal["across_um"]])).T)
            row["stay"] = dict(from_goal_um=off.tolist(), largest_from_goal_um=float(off.max()), end_from_goal_um=float(off[-1]))
        rows.append(row)
        for step in history:
            if "seen" not in step:                                    # 任务不是正常结束时最后一个动作没有结果
                continue
            said = np.array(step["said"]["move_um"] if step["candidate"] is not None else [0.0, 0.0])
            gap = np.array(step["seen"]["move_um"]) - said
            kind = "off" if step["candidate"] is None else "transport" if step["candidate"] in moving else "hold"
            act = dict(task=name, kind=kind, candidate=step["candidate"], steps=step["steps"], gap=gap, said=said)
            if "drift_um" in step:
                act.update(left=gap - np.array(step["drift_um"]) * step["steps"], held_at=step["held_at"], placed=step["waypoint"]["along_um"] is not None)
            actions.append(act)
    return rows, actions, errors


def predictions(actions, ranges):
    """模型的位置预测和实际的差落在第 59 节范围里的次数，和每一步还差多少（见本文件开头的 predictions）。"""
    with_b = bool(actions) and "left" in actions[0]
    inside = lambda act, key: bool(np.hypot(*act[key]) <= ranges[act["kind"] == "transport"])
    made = dict(actions=len(actions), inside=sum(inside(act, "gap") for act in actions), by_kind={})
    if with_b:
        made["inside_with_b"] = sum(inside(act, "left") for act in actions)
    for kind in ("off", "hold", "transport"):
        mine = [act for act in actions if act["kind"] == kind]
        some = dict(actions=len(mine), inside=sum(inside(act, "gap") for act in mine))
        if mine:
            some["per_step_um"] = np.mean([act["gap"] / act["steps"] for act in mine], axis=0).tolist()
        if with_b:
            some["inside_with_b"] = sum(inside(act, "left") for act in mine)
            if mine:
                some["per_step_with_b_um"] = np.mean([act["left"] / act["steps"] for act in mine], axis=0).tolist()
        made["by_kind"][kind] = some
    return made


def settled_after(along):
    """b 的沿通道分量从第几次决策起一直留在“最后 SETTLED_LAST 次的平均”上下 SETTLED_UM 以内（从 0 数）。"""
    along = np.asarray(along)
    outside = np.flatnonzero(np.abs(along - along[-SETTLED_LAST:].mean()) > SETTLED_UM)
    return int(outside[-1] + 1) if len(outside) else 0


def summary(rows, actions, errors, ranges, reached_key, needed, cfg):
    """一遍闭环的小结（见本文件开头的“每一遍一项”）。"""
    reached, total = sum(one[reached_key] for one in rows), len(rows) + len(errors)
    bad = [one["name"] for one in rows if badly(one["ended"])]
    picked = {}
    for one in rows:
        for candidate in one["picked"]:
            picked["off" if candidate is None else str(candidate)] = picked.get("off" if candidate is None else str(candidate), 0) + 1
    made = dict(total=total, reached=reached, reached_share=reached / total, interval_95=wilson(reached, total),
                success=sum(one["success"] for one in rows), ended_badly=bad, errors=errors,
                not_reached=[f"{one['name']}: {one['ended']}" for one in rows if not one[reached_key]],
                steps=sum(one["steps"] for one in rows),
                picked=dict(sorted(picked.items(), key=lambda item: (item[0] == "off", int(item[0]) if item[0] != "off" else 0))),
                predictions=predictions(actions, ranges))
    if needed is not None:
        made.update(passed=bool(reached >= needed and not bad and not errors), reached_needed=needed)
    drifted = [one for one in rows if "drift_um" in one]
    if drifted:
        ends = np.array([one["drift_um"][-1] for one in drifted])
        after = [settled_after([b[0] for b in one["drift_um"]]) for one in drifted]
        made["drift"] = dict(start_um=cfg["drift"].get("expected_um", [0.0, 0.0]), mix=cfg["drift"]["mix"],
                             end_um=dict(mean=ends.mean(0).tolist(), least=ends.min(0).tolist(), most=ends.max(0).tolist()),
                             settled_after=dict(median=float(np.median(after)), most=int(max(after)), by_task={one["name"]: k for one, k in zip(drifted, after)}))
        held = [act for act in actions if act["kind"] == "hold"]
        off = [act for act in held if act["held_at"] is not None and act["held_at"][0] > 0]
        share = {pit: dict(said=[], seen=[]) for pit in PITS}
        for act in off:
            if act["held_at"][0] >= SHARE_MIN_UM:                     # 朝声阱走了偏开距离的几成：模型原本说的、相机看到的
                toward = np.array([np.sin(act["held_at"][1]), np.cos(act["held_at"][1])])   # （沿、横）：角度从“横跨往右”起逆时针
                mine = share[next(pit for pit, numbers in PITS.items() if act["candidate"] in numbers)]
                mine["said"].append(float(act["said"] @ toward / act["held_at"][0]))
                mine["seen"].append(float((act["gap"] + act["said"]) @ toward / act["held_at"][0]))
        made["held"] = dict(picked=len(held), off_centre=len(off), off_centre_clearly=sum(act["held_at"][0] >= SHARE_MIN_UM for act in off),
                            aimed_too_far=sum(act["held_at"] is None and act["placed"] for act in held),
                            no_position=sum(not act["placed"] for act in held),
                            offset_um=dict(mean=float(np.mean([act["held_at"][0] for act in off])), most=float(max(act["held_at"][0] for act in off))) if off else None,
                            share={pit: dict(actions=len(some["said"]),
                                             **{who: dict(median=float(np.median(some[who])), quartiles=np.percentile(some[who], [25, 75]).tolist(), each=some[who])
                                                for who in ("said", "seen")})
                                   for pit, some in share.items() if some["said"]})
    stay = {one["name"]: one["stay"] for one in rows if "stay" in one}
    if stay:
        made["stay"] = stay
    over = {one["name"]: one["overshoot_um"] for one in rows if "overshoot_um" in one}
    if over:
        made["overshoot"] = over
    made["tasks"] = rows
    return made


def slope_loop(folder, ranges):
    """试验一、试验三的一遍（或者第 65 节“只加坡”的一遍）。"""
    cfg = json.loads((folder / "config.json").read_text())
    rows, actions, errors = rows_of(folder, lambda task: SLOPE_TASKS[task["goal_index"]], cfg["criteria"]["reached_within_um"])
    made = summary(rows, actions, errors, ranges, "reached_position", cfg["criteria"]["reached_min"], cfg)
    made["by_task"] = {kind: sum(one["reached_position"] for one in rows if one["task"] == kind) for kind in SLOPE_TASKS}
    return dict(folder=str(folder), tilt_deg=cfg["run_changes"]["simulation"]["tilt_deg"], **made)


def five_groups(setting_dir, ranges, needed=None):
    """确认考试的五组合成一项（试验二，或者参照的那一遍）。"""
    rows, actions, errors, by_group, cfg = [], [], {}, {}, None
    for group in GROUPS:
        folder = setting_dir / group
        cfg = json.loads((folder / "config.json").read_text())
        mine, acted, wrong = rows_of(folder, lambda task: group, cfg["tasks"]["move"]["tolerance_um"])
        for one in mine:                                              # 各组里任务的名字相同，前面加上组名
            one["name"] = f"{group}/{one['name']}"
        rows, actions = rows + mine, actions + acted
        errors.update({f"{group}/{name}": line for name, line in wrong.items()})
        by_group[group] = dict(tasks=len(mine) + len(wrong), reached=sum(one["success"] for one in mine))
    return dict(folder=str(setting_dir), **summary(rows, actions, errors, ranges, "success", needed, cfg), by_group=by_group)


def main(tests_dir, range_json, out_json):
    tests_dir, listed = Path(tests_dir), json.loads(Path(range_json).read_text())["ranges"]
    ranges = {True: listed["transport"]["position_um"]["range"], False: listed["other"]["position_um"]["range"]}
    slope = {}
    for tilt in (0, 5, 10):
        slope[str(tilt)] = dict(before=slope_loop(BEFORE / f"slope_{tilt}deg", ranges))
        for name, folder in (("feedback", tests_dir / f"slope_{tilt}deg"), ("planned", tests_dir / f"slope_{tilt}deg_planned")):
            if folder.is_dir():
                slope[str(tilt)][name] = slope_loop(folder, ranges)
    needed = json.loads((tests_dir / "exam" / GROUPS[0] / "config.json").read_text())["criteria"]["total_model_reached_min"]
    record = dict(what="README 第 66 节三个闭环试验的结果（data/20261228_run_scripts/drift_tests/report.py）",
                  range_um=dict(transport=ranges[True], other=ranges[False]),
                  regression=json.loads((tests_dir / "regression" / "SAME_STEPS.json").read_text()), slope=slope,
                  exam=five_groups(tests_dir / "exam", ranges, needed), reference=five_groups(REFERENCE, ranges))
    for folder in sorted(tests_dir.glob("rehearsal*")):
        record["rehearsal"] = slope_loop(folder, ranges)
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print("regression same:", record["regression"]["same"])
    loops = [(f"slope {tilt} {name}", one) for tilt, some in slope.items() for name, one in some.items()]
    loops += [("exam", record["exam"]), ("reference", record["reference"])] + ([("rehearsal", record["rehearsal"])] if "rehearsal" in record else [])
    for name, one in loops:
        print(name, {item: one[item] for item in ("total", "reached", "success", "ended_badly", "errors", "not_reached", "steps", "picked")},
              "passed:", one.get("passed"), one.get("by_task", one.get("by_group")))
        print("   predictions:", json.dumps({key: value for key, value in one["predictions"].items() if key != "by_kind"}),
              {kind: {key: (np.round(value, 2).tolist() if isinstance(value, list) else value) for key, value in some.items()}
               for kind, some in one["predictions"]["by_kind"].items()})
        if "drift" in one:
            print("   drift:", json.dumps({key: value for key, value in one["drift"].items() if key != "settled_after"}),
                  "settled after", one["drift"]["settled_after"]["median"], one["drift"]["settled_after"]["most"],
                  "| held:", json.dumps({key: value for key, value in one["held"].items() if key != "share"}))
            for pit, some in one["held"]["share"].items():
                print("      toward the pit ÷ offset,", pit, some["actions"], *(f"{who} {some[who]['median']:.2f} {np.round(some[who]['quartiles'], 2).tolist()}" for who in ("said", "seen")))
        for task, stay in one.get("stay", {}).items():
            print("   stay", task, round(stay["largest_from_goal_um"], 1), round(stay["end_from_goal_um"], 1))
        if "overshoot" in one:
            print("   overshoot:", {task: round(value, 1) for task, value in one["overshoot"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
