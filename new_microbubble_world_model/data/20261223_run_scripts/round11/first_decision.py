"""README 第 60 节（“第十一轮：冻结配置的确认考试”）跑之前的第三项核对：每条 model 任务第一次决策该挑哪个候选。不跑仿真、不跑模型。

用法（在本工程根目录）：python data/20261223_run_scripts/round11/first_decision.py ARCHIVE_DIR EXAM_DIR OUT_JSON
    ARCHIVE_DIR = 一遍已经跑完的闭环（同样四个起点、同一版模型、同样 18 个候选；用 data/20261222_closed_loop_lead_20_steps_lengthened）
    EXAM_DIR    = 这一轮的结果文件夹，五组各在 EXAM_DIR/<组名>，已经用 closed_loop tasks 列好任务（只要 TASK.json）

做法：新任务和存档里同一个起点的任务从同一个状态出发，模型对每个候选的回答只看状态和旋钮，和任务的目标无关。所以把存档里第一次决策
记下的三份模型的回答（HISTORY.json 第一项的 models）拿来，换上新任务的路标，用 planner/closed_loop.py 自己的 waypoint_at、leads_to、
weighed、cost_of 重算每个候选的 D，照 control 的规矩挑：把握超过 hazard_max 的不参加，D 最小的那个比“全关”的 D 小就挑它。第一次决策时
任务还剩 10 步以上，没有装不下的候选。

搬运的四个候选的旋钮跟着提前量走，提前量又跟着路标走（leads_to）。新任务算出的提前量和存档里（同种任务的那一条）不一样的候选：另一种任务
的存档里提前量相同的，用那一条里的回答；两条都不同的，这个候选没有存档的回答，不参加（no_archived_answer），这条任务的核对只算参考。"""
import json
import sys
from pathlib import Path

import numpy as np

from worldmodel.planner import closed_loop

GROUPS = ("back", "far", "across", "rounder", "move_reshape")
EXPECTED = dict(back={seed: 26 for seed in (130055, 130063, 130071, 130079)},        # 清单里用户算的：这一步该挑的候选号
                far={seed: 24 for seed in (130055, 130063, 130071, 130079)},
                across={seed: 23 for seed in (130055, 130063, 130071, 130079)},      # 清单说明这一组不当硬核对
                rounder={130071: 23, 130079: 7},
                move_reshape={seed: 24 for seed in (130055, 130063, 130071, 130079)})

archive_dir, exam_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
first = lambda kind, seed: json.loads((archive_dir / "tasks" / f"{kind}_{seed}_model" / "HISTORY.json").read_text())[0]
record = {}
for group in GROUPS:
    cfg = json.loads(Path(f"configs/closed_loop_exam_{group}.json").read_text())
    moving = cfg["transport"]["numbers"]
    for path in sorted((exam_dir / group / "tasks").glob("*_model/TASK.json")):
        task = json.loads(path.read_text())
        entry = first(task["kind"], task["seed"])
        other = first("shape" if task["kind"] == "move" else "move", task["seed"])
        state, numbers = entry["state"], entry["numbers"]
        place = (state["along_um"], state["across_um"])
        aim, which, _ = closed_loop.waypoint_at(cfg, task, [], state["ratio_ln"], place)
        leads = closed_loop.leads_to(task["transport"], aim, place)
        answers = {name: np.array(value) for name, value in entry["models"].items()}
        borrowed, missing = [], []
        for k, number in enumerate(moving):                           # 提前量和存档不一样的搬运候选
            c = numbers.index(number)
            if entry["ahead_um"][k] == leads[k]:
                continue
            if other["ahead_um"][k] == leads[k]:
                for name in answers:
                    answers[name][:, c] = np.array(other["models"][name])[:, c]
                borrowed.append(number)
            else:
                missing.append(number)
        scored = closed_loop.weighed(answers, aim, cfg["cost"])
        stay = closed_loop.cost_of(state["ratio_ln"], place, aim, cfg["cost"])
        blocked = [p > cfg["hazard_max"] for p in scored["failure"]]
        open_ = [c for c in range(len(numbers)) if not blocked[c] and numbers[c] not in missing]
        best = min(open_, key=lambda c: scored["distance"][c])
        pick = numbers[best] if scored["distance"][best] < stay else None
        record[f"{group}/{task['name']}"] = dict(
            group=group, seed=task["seed"], waypoint=dict(index=which, **{name: aim.get(name) for name in ("along_um", "across_um", "ratio_ln")}),
            ahead_um=leads, ahead_um_in_archive=entry["ahead_um"], answer_from_the_other_archived_task=borrowed, no_archived_answer=missing,
            blocked=[numbers[c] for c in range(len(numbers)) if blocked[c]], candidate=pick, distance=scored["distance"][best],
            distance_of_staying=stay, distances=dict(zip(map(str, numbers), scored["distance"])), expected=EXPECTED[group][task["seed"]],
            as_expected=bool(pick == EXPECTED[group][task["seed"]]))
        one = record[f"{group}/{task['name']}"]
        print(f"{group:13s}{task['name']:19s}picks {pick}, D {one['distance']:.2f}, all off {stay:.2f}, expected {one['expected']}, leads {leads}"
              + (f", archived answer borrowed for {borrowed}" if borrowed else "") + (f", no archived answer for {missing}" if missing else ""))
out_json.write_text(json.dumps(record, indent=1) + "\n")
