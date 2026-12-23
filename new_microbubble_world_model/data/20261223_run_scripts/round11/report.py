"""README 第 60 节（“第十一轮：冻结配置的确认考试”）要报的数：五组闭环（各自 collect 过）合起来的表、每组的小结、model 的 18 条任务的
总判据，再加三样顺带的：第一次决策和跑之前的核对是不是一样、第 ④ 组里 4 号候选的情况、实测的误差范围在新任务上盖住多少。

用法（在本工程根目录；只读记录，不跑仿真、不跑模型）：
    python data/20261223_run_scripts/round11/report.py EXAM_DIR RANGE_JSON OUT_JSON
    EXAM_DIR   = data/20261223_closed_loop_exam（五组各在 EXAM_DIR/<组名>；FIRST_DECISION.json 是跑之前 first_decision.py 写的）
    RANGE_JSON = models/20261222_unit_tolerance/ERROR_RANGE.json（planner/error_range.py calibrate 写的）

OUT_JSON 的内容：
    tasks            每条任务一行：哪一组、哪个起点、哪种控制器、到位没有（RESULT.json 的 success：步数上限以内到了目标，没有出事，没有出画面）、
                     用了几步、上限几步、怎么结束的、结束时离目标位置多远（微米；只管形状的任务是 None）、结束时的 ln(长 ÷ 宽) 减目标的、
                     累计掉块、每次决策挑的候选
    groups           每组、每种控制器：几条、到位几条、出事的（因为出事、被甩或仿真提前结束而结束的，同 closed_loop.py collect 的判据 2-1）、
                     出了画面的、步数用完的各是哪几条
    model_total      model 的全部任务：到位几条、出事几条，和配置的 criteria 里 total_model_reached_min、total_model_ended_badly_max 比
    first_decisions  model 的每条任务第一次决策实际挑的候选，和 FIRST_DECISION.json（用存档的预测算的）比
    candidate_4      第 ④ 组 model 的任务里每一次决策：挑了几号、4 号候选（点形声阱、两对）的把握 p、是不是被界线挡掉、它的 D；
                     小结：一共几次决策、挑了 4 号几次、最多连着几次、4 号被挡了几次
    error_range      planner/error_range.py 的 inside 在 model 的任务上的结果（两类动作、两个量各有几条落在范围内）：all = 五组的全部
                     样本；new = 去掉和标范围时用过的决策重复的（起点、任务种类、动作前的状态、候选、提前量都相同）以后剩下的"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.planner import error_range

GROUPS = ("back", "far", "across", "rounder", "move_reshape")
POINT_TWO_PAIRS = 4                                                   # 4 号候选：点形声阱、两对


def badly(ended):
    """一条任务是不是因为出事、被甩或仿真提前结束而结束的（同 closed_loop.py collect 的判据 2-1）。"""
    return ended.startswith(("event", "simulation ended")) or ended == "flung"


exam_dir, range_json, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
loops = {group: json.loads((exam_dir / group / "CLOSED_LOOP.json").read_text()) for group in GROUPS}
criteria = loops[GROUPS[0]]["config"]["criteria"]
expected = json.loads((exam_dir / "FIRST_DECISION.json").read_text())
rows, groups, firsts, fours = [], {}, {}, {}
for group, loop in loops.items():
    for listed in loop["results"]:
        one = json.loads((exam_dir / group / "tasks" / listed["name"] / "RESULT.json").read_text())
        state, goal = one["state"], one["goal"]
        rows.append(dict(
            group=group, name=one["name"], seed=one["seed"], long=one["long"], controller=one["controller"], reached=one["success"], steps=one["steps"],
            steps_allowed=goal["steps"], ended=one["ended"],
            position_error_um=float(np.hypot(state["along_um"] - goal["along_um"], state["across_um"] - goal["across_um"]))
            if state is not None and "along_um" in goal else None,
            shape_error_ln=None if state is None else state["ratio_ln"] - goal["ratio_ln"], split_cumulative=one.get("split_cumulative"),
            picked=[step["candidate"] for step in one["history"]]))
        if one["controller"] != "model":
            continue
        key = f"{group}/{one['name']}"
        firsts[key] = dict(candidate=one["history"][0]["candidate"], before_the_run=expected[key]["candidate"],
                           same=one["history"][0]["candidate"] == expected[key]["candidate"],
                           no_archived_answer_before_the_run=expected[key]["no_archived_answer"])
        if group == "rounder":
            at = lambda step: step["numbers"].index(POINT_TWO_PAIRS)
            fours[one["name"]] = [dict(step=step["step"], candidate=step["candidate"], failure_of_4=step["failure"][at(step)],
                                       blocked_4=step["blocked"][at(step)], distance_of_4=step["distance"][at(step)],
                                       distance_of_staying=step["distance_of_staying"]) for step in one["history"]]
    groups[group] = {}
    for controller in loop["config"]["controllers"]:
        mine = [one for one in rows if one["group"] == group and one["controller"] == controller]
        groups[group][controller] = dict(
            tasks=len(mine), reached=sum(one["reached"] for one in mine), steps_of_reached=[one["steps"] for one in mine if one["reached"]],
            ended_by_event_flung_or_simulation_end=[one["name"] for one in mine if badly(one["ended"])],
            out_of_view=[one["name"] for one in mine if one["ended"] == "out of view"],
            steps_used_up=[one["name"] for one in mine if one["ended"] == "steps used up"],
            other_ends=[f"{one['name']}: {one['ended']}" for one in mine
                        if not one["reached"] and not badly(one["ended"]) and one["ended"] not in ("out of view", "steps used up")])

model = [one for one in rows if one["controller"] == "model"]
bad = [f"{one['group']}/{one['name']}" for one in model if badly(one["ended"])]
total = dict(tasks=len(model), tasks_expected=criteria["total_model_tasks"], reached=sum(one["reached"] for one in model),
             reached_needed=criteria["total_model_reached_min"], ended_by_event_flung_or_simulation_end=bad,
             ended_badly_allowed=criteria["total_model_ended_badly_max"], out_of_view=[f"{one['group']}/{one['name']}" for one in model
                                                                                        if one["ended"] == "out of view"])
total["passed"] = dict(all_tasks_finished=total["tasks"] == total["tasks_expected"], not_failing=len(bad) <= total["ended_badly_allowed"],
                       reached=total["reached"] >= total["reached_needed"])
runs = lambda picks: max((len(run) for run in "".join("4" if pick == POINT_TWO_PAIRS else " " for pick in picks).split()), default=0)
four = dict(decisions={name: steps for name, steps in fours.items()},
            summary={name: dict(decisions=len(steps), picked_4=sum(step["candidate"] == POINT_TWO_PAIRS for step in steps),
                                longest_run_of_4=runs([step["candidate"] for step in steps]), blocked_4=sum(step["blocked_4"] for step in steps))
                     for name, steps in fours.items()})

ranges = json.loads(range_json.read_text())
controller, new_loops = ranges["config"]["controller"], [str(exam_dir / group) for group in GROUPS]
some, counts = error_range.samples(new_loops, controller)
fresh = [one for one in error_range.samples([*ranges["config"]["loops"], *new_loops], controller)[0] if one["loop"] in new_loops]
covered = dict(ranges={action: {quantity: ranges["ranges"][action][quantity]["range"] for quantity in error_range.QUANTITIES}
                       for action in error_range.ACTIONS},
               all=dict(samples=counts, inside=error_range.inside(some, ranges["ranges"])),
               new=dict(kept=len(fresh), repeats_of_calibration_decisions=len(some) - len(fresh), inside=error_range.inside(fresh, ranges["ranges"])))

record = dict(what="第十一轮确认考试的汇总（data/20261223_run_scripts/round11/report.py 写的；README 第 60 节）", groups_in_order=list(GROUPS),
              criteria={name: value for name, value in criteria.items() if name != "use"}, tasks=rows, groups=groups, model_total=total,
              first_decisions=firsts, candidate_4=four, error_range=covered)
out_json.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")

number = lambda value, digits: "–" if value is None else f"{value:.{digits}f}"
for one in rows:
    print(f"{one['group']:13s}{one['name']:19s}{'reached' if one['reached'] else 'not reached':12s}steps {one['steps']:2d}/{one['steps_allowed']:2d}  "
          f"{one['ended']:28s}position {number(one['position_error_um'], 1):>6s}  shape {number(one['shape_error_ln'], 3):>7s}  picked {one['picked']}")
print(json.dumps(dict(groups={group: {controller: {key: value for key, value in made.items() if key in ("tasks", "reached") or (value and key != "steps_of_reached")}
                                      for controller, made in both.items()} for group, both in groups.items()},
                      model_total=total, first_decisions_same=f"{sum(one['same'] for one in firsts.values())} of {len(firsts)}",
                      first_decisions_different={key: one for key, one in firsts.items() if not one["same"]},
                      candidate_4=four["summary"], error_range=dict(all=covered["all"]["inside"], new=covered["new"])), indent=1, ensure_ascii=False))
