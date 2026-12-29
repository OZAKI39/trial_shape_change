"""README 第 67 节三个闭环试验要报的数：每条任务一行、每一遍的小结和过关线，再加清单里只报告不设线的几样。

用法（在本工程根目录；只读记录，不跑仿真、不跑模型）：
    python -B data/20261228_run_scripts/integral_hold/report.py TESTS_DIR RANGE_JSON OUT_JSON
    TESTS_DIR  = data/20261228_integral_hold（run.sh 写的各个文件夹）
    RANGE_JSON = models/20261222_unit_tolerance/ERROR_RANGE.json（第 59 节的误差范围）

OUT_JSON 的内容：
    regression、regression_drift   两条回归（small_tests/same_steps.py 写的 SAME_STEPS.json）：不写 drift 一节、只写第 66 节的 drift 一节时，
                 和原来的记录是不是每一步相同（TESTS_DIR 里没有这两个文件夹时不写这两项；README 第 71 节的那一遍没有另跑回归）
    slope        试验一“只加坡，再做一遍”：{坡度: {lines 丙, integral 丁, feedback 第 66 节的甲, without 第 65 节不带 b 的那一遍}}
    exam         试验二“平放的考试”：{lines, integral, feedback 第 66 节的那一遍, reference 第 61 节打开显卡开关的那一遍}，各是五组合起来
    rehearsal    试验三“排练”（跑了才有）：{做法: 一遍}
每一遍一项：
    total、reached（过关线数的那一列。试验一、三：团心离目标位置不超过 criteria.reached_within_um；步数上限超过 criteria.counted_steps 的
        任务按第 counted_steps 步以后的位置数，不到这一步就结束的和别的任务按结束时数。试验二：RESULT.json 的 success）、
        interval_95（到位率的 95 % Wilson 区间）、reached_at_end（都按结束时数）、success、ended_badly（因为出事、被甩或仿真提前结束而
        结束的）、errors（程序报错停下、没有 RESULT.json 的任务和日志的最后一行）、not_reached、passed 和 reached_needed、
        steps（各条任务的步数加起来）、picked（每个候选被挑中的次数；off = 全关）、one_pair_picked（一对的坑 0–4 被挑中几次）、
        by_task 或 by_group（每种任务、每组到位几条）
    predictions  模型的位置预测和实际的差：actions 做完的动作数（连全关）；inside、inside_with_b 差的大小落在第 59 节范围里的次数，不带 b、
        带 b（带 b 的差 = 差 − 这次决策用的 b × 步数；没有 b 的那几遍只有前一个）；by_kind：全关 off、保持用的候选 hold、搬运 transport
        各自的 actions、inside、inside_with_b 和每一步还差多少 per_step_um、per_step_with_b_um（沿、横）
    drift        带 b 的才有：end_um 各条任务结束时的 b（沿、横）的平均和最小、最大；steady = 最后 STEADY_LAST 次决策的 b（沿通道的分量）
        都在它们的平均上下 STEADY_UM 以内的任务有几条（tasks 条里；只数决策不少于 STEADY_LAST 次的），by_task 每条任务稳没稳、
        从第几次决策起一直留在那个平均上下 STEADY_UM 以内（从 0 数）
    integral     有偏移量 c 的才有：同 drift 的算法（两个分量一起看：离最后 STEADY_LAST 次的平均不超过 STEADY_UM 微米），by_task 另有
        end_um（最后 STEADY_LAST 次的平均）、largest_um（c 最长到过多少）、capped（顶到 transport.ahead_um 的决策次数）、
        updated（累加过几次）
    held         带 b 的才有：保持用的候选被挑中 picked 次，其中零线／对准点偏开团心的 off_centre 次（不少于 OFFSET_MIN_UM 的
        off_centre_clearly 次，正好放在 transport.ahead_um 处的 at_limit 次），offset_um 偏了多远的平均和最大；by_candidate 每个候选号各偏开几次
    stay         稳住的任务每条一项：largest_from_goal_um 团离目标最远到过多少（每一步旋钮以后量一次）、end_from_goal_um 结束时多少、
        steps_within 多少步在 criteria.reached_within_um 以内、from_goal_um 每一步以后的
    against      逆着推力搬的任务每条一项：reached_at_counted、reached_at_end、steps 用了几步、transports 做了几个搬运动作、
        net_um 每个搬运动作朝目标净走多少（平均）、net_each_um 各个的、from_goal_um 每次决策时沿通道离目标多远
    tasks        每条任务一行：name、start、long、task、reached、reached_at_end、success、ended、steps、steps_allowed、position_error_um、
        error_along_um、error_across_um（结束时的偏差和它沿通道、横跨通道的两个分量；团心 − 目标）、counted_error_um、
        counted_along_um、counted_across_um（步数上限超过 counted_steps 的任务：第 counted_steps 步以后的）、shape_error_ln、
        split_cumulative、picked、drift_um、integral_um、held_at（每次决策用的 b、c 和保持用的候选偏开团心多远、朝哪边）、
        along_um、across_um（起点和每次决策以后的团心位置，相对目标）、steps_at
"""
import json
import sys
from pathlib import Path

import numpy as np

SLOPE_TASKS = ("stay", "with", "against")                             # tasks.goals.by_start 里每个起点的三个目标，依次是这三种
GROUPS = ("back", "far", "across", "rounder", "move_reshape")
METHODS = ("lines", "integral")                                       # 这一轮的两种做法：清单里的丙、丁
REFERENCE = Path("data/20261224_closed_loop_exam_group_gpu")          # 试验二的参照：第 61 节打开显卡开关的那一遍
FEEDBACK = Path("data/20261228_drift_tests")                          # 第 66 节的甲（b 初值 0，保持用的候选 0–9 都可以偏开）
WITHOUT = Path("data/20261228_small_tests")                           # 第 65 节不带 b 的那一遍
STEADY_UM = 2.0                                                       # b、c 算“稳下来了”：留在最后几次的平均上下这么多以内
STEADY_LAST = 4                                                       # “最后几次”是几次决策
OFFSET_MIN_UM = 5.0                                                   # 坑偏开团心不少于这么远才算“明显偏开”
ONE_PAIR = (0, 1, 2, 3, 4)                                            # 一对的坑（长条 0–3、圆 4）


def wilson(count, total, z=1.959964):
    """比例 count ÷ total 的 95 % Wilson 区间 [低, 高]。"""
    share, spread = count / total, z * np.sqrt(count * (total - count) / total + z * z / 4) / total
    return [float((share + z * z / (2 * total) - spread) / (1 + z * z / total)), float((share + z * z / (2 * total) + spread) / (1 + z * z / total))]


def badly(ended):
    """一条任务是不是因为出事、被甩或仿真提前结束而结束的（同 closed_loop.py collect 的判据 2-1）。"""
    return ended.startswith(("event", "simulation ended")) or ended == "flung"


def steady(values):
    """一列按决策排的数（每个是一个数或一对数）稳没稳：最后 STEADY_LAST 个离它们的平均都不超过 STEADY_UM。返回（稳没稳,
    从第几个起一直留在那个平均上下 STEADY_UM 以内（从 0 数）, 那个平均）；不够 STEADY_LAST 个时是（None, None, None）。"""
    values = np.asarray(values, float).reshape(len(values), -1)
    if len(values) < STEADY_LAST:
        return None, None, None
    level = values[-STEADY_LAST:].mean(0)
    outside = np.flatnonzero(np.hypot(*(values - level).T) > STEADY_UM) if values.shape[1] == 2 else np.flatnonzero(np.abs(values[:, 0] - level[0]) > STEADY_UM)
    since = int(outside[-1] + 1) if len(outside) else 0
    return bool(since <= len(values) - STEADY_LAST), since, level.tolist()


def rows_of(folder, task_of, within_um, counted_steps=None):
    """一个闭环文件夹里每条任务一行（见本文件开头）、每个做完的动作一行，和程序报错停下的任务（名字: 日志的最后一行）。
    counted_steps：步数上限超过它的任务，reached 按第 counted_steps 步以后的位置数（试验一、三）；None = 都按结束时数。"""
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
        spot = np.array([goal["along_um"], goal["across_um"]]) if placed else None
        off = None if state is None or not placed else np.array([state["along_um"], state["across_um"]]) - spot
        away = None if off is None else float(np.hypot(*off))
        at_end = bool(away is not None and away <= within_um)
        row = dict(name=name, start=one["seed"], long=one["long"], task=task_of(task), reached=at_end, reached_at_end=at_end,
                   success=one["success"], ended=one["ended"], steps=one["steps"], steps_allowed=goal["steps"], position_error_um=away,
                   error_along_um=None if off is None else float(off[0]), error_across_um=None if off is None else float(off[1]),
                   shape_error_ln=None if state is None else state["ratio_ln"] - goal["ratio_ln"], split_cumulative=one.get("split_cumulative"),
                   picked=[step["candidate"] for step in history])
        per_step = None                                               # 每一步旋钮以后团心相对目标的位置（样本里所控制的团一步以后的位置）
        if placed:
            samples = np.load(task_dir / "SAMPLES.npz")
            mine = np.flatnonzero((samples["step"] >= task["fork_step"]) & (samples["clump"] == 0))
            mine = mine[np.argsort(samples["step"][mine])]
            per_step = samples["after"][mine, 0, :2] - spot
        if counted_steps is not None and goal["steps"] > counted_steps and one["steps"] > counted_steps:
            counted = per_step[counted_steps - 1]
            row.update(reached=bool(np.hypot(*counted) <= within_um), counted_error_um=float(np.hypot(*counted)),
                       counted_along_um=float(counted[0]), counted_across_um=float(counted[1]))
        if history and "drift_um" in history[0]:
            row.update(drift_um=[step["drift_um"] for step in history], held_at=[step["held_at"] for step in history])
        if history and "integral_um" in history[0]:
            row["integral_um"] = [step["integral_um"] for step in history]
        if placed:
            states = [step["state"] for step in history] + ([state] if state is not None else [])
            row.update(along_um=[each["along_um"] - goal["along_um"] for each in states], across_um=[each["across_um"] - goal["across_um"] for each in states],
                       steps_at=[0] + np.cumsum([step.get("steps", 1) for step in history]).tolist()[:len(states) - 1])
        if goal.get("stay"):
            far = np.hypot(*per_step.T)
            row["stay"] = dict(from_goal_um=far.tolist(), largest_from_goal_um=float(far.max()), end_from_goal_um=float(far[-1]),
                               steps_within=int(np.sum(far <= within_um)), steps=len(far))
        rows.append(row)
        way = None if not placed or not history else spot - np.array([history[0]["state"]["along_um"], history[0]["state"]["across_um"]])
        for step in history:
            if "seen" not in step:                                    # 任务不是正常结束时最后一个动作没有结果
                continue
            said = np.array(step["said"]["move_um"] if step["candidate"] is not None else [0.0, 0.0])
            gap = np.array(step["seen"]["move_um"]) - said
            kind = "off" if step["candidate"] is None else "transport" if step["candidate"] in moving else "hold"
            act = dict(task=name, kind=kind, candidate=step["candidate"], steps=step["steps"], gap=gap, said=said)
            if kind == "transport" and way is not None and np.hypot(*way) > 0:   # 这个搬运动作朝任务的目标（从起点看）净走了多少
                act["net_um"] = float(np.array(step["seen"]["move_um"]) @ way / np.hypot(*way))
            if "drift_um" in step:
                act.update(left=gap - np.array(step["drift_um"]) * step["steps"], held_at=step["held_at"])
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


def summary(rows, actions, errors, ranges, reached_key, needed, cfg):
    """一遍闭环的小结（见本文件开头的“每一遍一项”）。"""
    reached, total = sum(one[reached_key] for one in rows), len(rows) + len(errors)
    bad = [one["name"] for one in rows if badly(one["ended"])]
    picked = {}
    for one in rows:
        for candidate in one["picked"]:
            picked["off" if candidate is None else str(candidate)] = picked.get("off" if candidate is None else str(candidate), 0) + 1
    made = dict(total=total, reached=reached, reached_share=reached / total, interval_95=wilson(reached, total),
                reached_at_end=sum(one["reached_at_end"] for one in rows), success=sum(one["success"] for one in rows), ended_badly=bad, errors=errors,
                not_reached=[f"{one['name']}: {one['ended']}" for one in rows if not one[reached_key]],
                steps=sum(one["steps"] for one in rows),
                picked=dict(sorted(picked.items(), key=lambda item: (item[0] == "off", int(item[0]) if item[0] != "off" else 0))),
                one_pair_picked=sum(picked.get(str(number), 0) for number in ONE_PAIR),
                predictions=predictions(actions, ranges))
    if needed is not None:
        made.update(passed=bool(reached >= needed and not bad and not errors), reached_needed=needed)
    drifted = [one for one in rows if "drift_um" in one]
    if drifted:
        ends = np.array([one["drift_um"][-1] for one in drifted])
        each = {one["name"]: steady([b[0] for b in one["drift_um"]]) for one in drifted}
        made["drift"] = dict(mix=cfg["drift"]["mix"], end_um=dict(mean=ends.mean(0).tolist(), least=ends.min(0).tolist(), most=ends.max(0).tolist()),
                             tasks=sum(is_steady is not None for is_steady, _, _ in each.values()), steady=sum(bool(is_steady) for is_steady, _, _ in each.values()),
                             by_task={name: dict(steady=is_steady, since=since) for name, (is_steady, since, _) in each.items()})
        held = [act for act in actions if act["kind"] == "hold"]
        off = [act for act in held if act["held_at"] is not None and act["held_at"][0] > 0
               and ("held" not in cfg["drift"] or act["candidate"] in cfg["drift"]["held"])]
        made["held"] = dict(picked=len(held), off_centre=len(off), off_centre_clearly=sum(act["held_at"][0] >= OFFSET_MIN_UM for act in off),
                            at_limit=sum(act["held_at"][0] >= cfg["transport"]["ahead_um"] for act in off),
                            offset_um=dict(mean=float(np.mean([act["held_at"][0] for act in off])), most=float(max(act["held_at"][0] for act in off))) if off else None,
                            by_candidate={str(number): sum(act["candidate"] == number for act in off) for number in sorted({act["candidate"] for act in off})})
    pulled = [one for one in rows if "integral_um" in one]
    if pulled:
        limit, by_task = cfg["transport"]["ahead_um"], {}
        for one in pulled:
            c = np.array(one["integral_um"])
            is_steady, since, level = steady(c)
            by_task[one["name"]] = dict(steady=is_steady, since=since, end_um=level, largest_um=float(np.hypot(*c.T).max()),
                                        capped=int(np.sum(np.hypot(*c.T) >= limit - 1e-9)), updated=int(np.sum(np.any(np.diff(c, axis=0) != 0, axis=1))))
        made["integral"] = dict(gain=cfg["drift"]["integral"]["gain"], tasks=sum(some["steady"] is not None for some in by_task.values()),
                                steady=sum(bool(some["steady"]) for some in by_task.values()), capped=sum(some["capped"] for some in by_task.values()),
                                by_task=by_task)
    stay = {one["name"]: one["stay"] for one in rows if "stay" in one}
    if stay:
        made["stay"] = stay
    made["tasks"] = rows
    return made


def slope_loop(folder, ranges):
    """试验一、试验三的一遍（或者第 65、66 节“只加坡”的一遍）。"""
    cfg = json.loads((folder / "config.json").read_text())
    rows, actions, errors = rows_of(folder, lambda task: SLOPE_TASKS[task["goal_index"]], cfg["criteria"]["reached_within_um"],
                                    cfg["criteria"].get("counted_steps"))
    made = summary(rows, actions, errors, ranges, "reached", cfg["criteria"]["reached_min"], cfg)
    made["by_task"] = {kind: sum(one["reached"] for one in rows if one["task"] == kind) for kind in SLOPE_TASKS}
    against = {}
    for one in rows:
        if one["task"] == "against":
            net = [act["net_um"] for act in actions if act["task"] == one["name"] and "net_um" in act]
            against[one["name"]] = dict(reached_at_counted=one["reached"], reached_at_end=one["reached_at_end"], steps=one["steps"], transports=len(net),
                                        net_um=float(np.mean(net)) if net else None, net_each_um=net, from_goal_um=one["along_um"])
    made["against"] = against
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
        for act in acted:
            act["task"] = f"{group}/{act['task']}"
        rows, actions = rows + mine, actions + acted
        errors.update({f"{group}/{name}": line for name, line in wrong.items()})
        by_group[group] = dict(tasks=len(mine) + len(wrong), reached=sum(one["success"] for one in mine))
    return dict(folder=str(setting_dir), **summary(rows, actions, errors, ranges, "success", needed, cfg), by_group=by_group)


def main(tests_dir, range_json, out_json):
    tests_dir, listed = Path(tests_dir), json.loads(Path(range_json).read_text())["ranges"]
    ranges = {True: listed["transport"]["position_um"]["range"], False: listed["other"]["position_um"]["range"]}
    record = dict(what="README 第 67 节三个闭环试验的结果（data/20261228_run_scripts/integral_hold/report.py）",
                  range_um=dict(transport=ranges[True], other=ranges[False]),
                  **{name: json.loads((tests_dir / name / "SAME_STEPS.json").read_text()) for name in ("regression", "regression_drift")
                     if (tests_dir / name).is_dir()}, slope={}, exam={})
    for tilt in (0, 5, 10):
        record["slope"][str(tilt)] = {method: slope_loop(tests_dir / method / f"slope_{tilt}deg", ranges) for method in METHODS
                                      if (tests_dir / method / f"slope_{tilt}deg").is_dir()}
        record["slope"][str(tilt)].update(feedback=slope_loop(FEEDBACK / f"slope_{tilt}deg", ranges), without=slope_loop(WITHOUT / f"slope_{tilt}deg", ranges))
    for method in METHODS:
        if (tests_dir / method / "exam").is_dir():
            needed = json.loads((tests_dir / method / "exam" / GROUPS[0] / "config.json").read_text())["criteria"]["total_model_reached_min"]
            record["exam"][method] = five_groups(tests_dir / method / "exam", ranges, needed)
    record["exam"].update(feedback=five_groups(FEEDBACK / "exam", ranges), reference=five_groups(REFERENCE, ranges))
    rehearsed = {method: slope_loop(tests_dir / method / "rehearsal", ranges) for method in METHODS if (tests_dir / method / "rehearsal").is_dir()}
    if rehearsed:
        record["rehearsal"] = rehearsed
    Path(out_json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print("regressions same:", [record[name]["same"] for name in ("regression", "regression_drift") if name in record])
    loops = [(f"slope {tilt} {name}", one) for tilt, some in record["slope"].items() for name, one in some.items()]
    loops += [(f"exam {name}", one) for name, one in record["exam"].items()] + [(f"rehearsal {name}", one) for name, one in rehearsed.items()]
    for name, one in loops:
        print(name, {item: one[item] for item in ("total", "reached", "reached_at_end", "success", "ended_badly", "errors", "not_reached", "steps", "picked",
                                                  "one_pair_picked")}, "passed:", one.get("passed"), one.get("by_task", one.get("by_group")))
        print("   predictions:", json.dumps({key: value for key, value in one["predictions"].items() if key != "by_kind"}),
              {kind: {key: (np.round(value, 2).tolist() if isinstance(value, list) else value) for key, value in some.items()}
               for kind, some in one["predictions"]["by_kind"].items()})
        if "drift" in one:
            print("   b:", json.dumps({key: value for key, value in one["drift"].items() if key != "by_task"}),
                  "| held:", json.dumps(one["held"]))
        if "integral" in one:
            print("   c:", json.dumps({key: value for key, value in one["integral"].items() if key != "by_task"}))
            for task, some in one["integral"]["by_task"].items():
                print("      ", task, {key: (np.round(value, 1).tolist() if isinstance(value, list) else round(value, 1) if isinstance(value, float) else value)
                                       for key, value in some.items()})
        for task, stay in one.get("stay", {}).items():
            print("   stay", task, round(stay["largest_from_goal_um"], 1), round(stay["end_from_goal_um"], 1), stay["steps_within"], "of", stay["steps"])
        for task, some in one.get("against", {}).items():
            print("   against", task, {key: (round(value, 1) if isinstance(value, float) else value) for key, value in some.items()
                                       if key not in ("net_each_um", "from_goal_um")})
        for row in one["tasks"]:
            if not row["reached"] and row["position_error_um"] is not None:
                print("   not reached", row["name"], "end error along / across:", round(row["error_along_um"], 1), round(row["error_across_um"], 1),
                      "| at the counted step:", row.get("counted_along_um"), row.get("counted_across_um"))


if __name__ == "__main__":
    main(*sys.argv[1:])
