"""README 第 71 节第一部分，“连着走”的闭环另外要报的几样读数（用户 2026-12-29 “对第 70 节的答复”第一部分）。只读记录，不算仿真。
两条过关线和每次稳住、每个路标的数由 python -m worldmodel.planner.legs report 出（ROUTE_REPORT.json）；这里补它没有的：

用法（系统自带的 python3 就行）：
    python3 data/20261229_run_scripts/drift_share/route_readings.py OUT_DIR OUT_JSON
OUT_DIR   一遍连着走的闭环（closed_loop batch 做完的；里面是 config.json、tasks/<任务名>/）

每条任务（OUT_JSON 的 tasks）：
    ended、steps          怎么结束的、一共走了几步
    decisions             每次决策一项：step（这次决策的第一步的步号）、leg / point（对着第几段、这一段的点是第几个）、candidate
                          （挑的候选号；null = 全关）、action_steps（这个动作几步）、b_um（漂移量 b，沿、横）、c_um（偏移量 c，沿、横）、
                          blocked_by_hazard（失败的把握超过 hazard_max 被挡掉的候选有几个）、blocked_by_swirl（被漩涡检查挡掉的有几个）、
                          candidates（这次决策一共问了几个候选）
    steps_list            每一步一项：step、leg、point、candidate、move_um（这一步团心实际挪了多少：沿、横）、moved_um（挪动的长度）、
                          away_um（这一步走完时团心离当前的点多远；当前的点 = 这一步所属的那次决策对着的点）
                          团心 = 主要的团变成的最大的那个团（SAMPLES.npz 里 clump = 0 的那一条的第 0 个团）；一步以后主要的团不在了的
                          那一步 move_um、moved_um、away_um 是 null
    flung                 任务因为一步超过 flung_um 结束时：那一步的步号、挪动的长度，和它之前各步挪动的长度（last_moves_um，最多 6 步，
                          从早到晚，最后一个就是超过的那一步）
汇总（totals）：被 hazard_max 挡掉的、被漩涡检查挡掉的候选一共多少个（按“每次决策 × 每个候选”数），一共问了多少个；各种结束方式各几条。
"""
import json
import sys
from pathlib import Path

import numpy as np

out_dir, out_json = Path(sys.argv[1]), sys.argv[2]
config = json.loads((out_dir / "config.json").read_text())
record = dict(out_dir=str(out_dir), hazard_max=config["hazard_max"], flung_um=config["flung_um"], tasks=[])
for folder in sorted((out_dir / "tasks").iterdir()):
    task, result = (json.loads((folder / name).read_text()) for name in ("TASK.json", "RESULT.json"))
    history = json.loads((folder / "HISTORY.json").read_text())
    samples = np.load(folder / "SAMPLES.npz")
    main = samples["clump"] == 0
    place = {int(step): (before[0, :2], after[0, :2] if there[0] and not lost else None)       # 步号 → (这一步开始时的团心, 走完时的团心)
             for step, before, after, there, lost in zip(samples["step"][main], samples["before"][main], samples["after"][main],
                                                         samples["after_mask"][main], samples["lost"][main])}
    points = np.array(task["route"]["points_um"])
    decisions, steps_list = [], []
    for entry in history:
        hazard = int(sum(value is not None and value > config["hazard_max"] for value in entry["failure"]))
        decisions.append(dict(step=entry["step"], leg=entry["route"]["leg"], point=entry["route"]["point"], candidate=entry["candidate"],
                              action_steps=entry["steps"], b_um=entry["drift_um"], c_um=entry["integral_um"], blocked_by_hazard=hazard,
                              blocked_by_swirl=len(entry["swirl_blocked"]), candidates=len(entry["numbers"])))
        for step in range(entry["step"], entry["step"] + entry["steps"]):
            if step not in place:
                continue
            before, after = place[step]
            move = None if after is None else (after - before)
            steps_list.append(dict(step=step, leg=entry["route"]["leg"], point=entry["route"]["point"], candidate=entry["candidate"],
                                   move_um=None if move is None else move.tolist(), moved_um=None if move is None else float(np.hypot(*move)),
                                   away_um=None if after is None else float(np.hypot(*(after - points[entry["route"]["point"]])))))
    flung = None
    if result["ended"] == "flung":
        moves = [one["moved_um"] for one in steps_list]
        flung = dict(step=steps_list[-1]["step"], moved_um=moves[-1], last_moves_um=moves[-6:])
    record["tasks"].append(dict(name=task["name"], seed=task["seed"], ended=result["ended"], steps=result["steps"], decisions=decisions,
                                steps_list=steps_list, flung=flung))
every = [one for task in record["tasks"] for one in task["decisions"]]
endings = {}
for task in record["tasks"]:
    endings[task["ended"]] = endings.get(task["ended"], 0) + 1
record["totals"] = dict(decisions=len(every), candidates_asked=sum(one["candidates"] for one in every),
                        blocked_by_hazard=sum(one["blocked_by_hazard"] for one in every), blocked_by_swirl=sum(one["blocked_by_swirl"] for one in every),
                        endings=endings)
Path(out_json).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record["totals"], indent=1))
